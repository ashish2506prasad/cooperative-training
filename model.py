import torch
import torch.nn as nn
from torchvision.datasets import ImageFolder
from einops.layers.torch import Rearrange
from einops import rearrange, repeat
from torchsummary import summary
from config import ConfigModel as Config
import torch.nn.functional as F


class CNNClassifier(nn.Module):
    def __init__(self, nc=1, ncf=64):
        super(CNNClassifier, self).__init__()
        self.main = nn.Sequential(
            nn.Conv2d(nc, ncf, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ncf),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ncf, ncf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ncf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Conv2d(ncf * 2, ncf * 4, 3, 1, 0, bias=False),
            nn.Flatten(),
            nn.Linear(ncf * 100, ncf * 2),
            nn.ReLU(),

            nn.Linear(ncf * 2, 10)
        )

    def forward(self, input):
        return self.main(input)
    

# --- MLP Classifier ---
class MLPClassifier(nn.Module):
    def __init__(self, input_dim=784, hidden_dim=128):
        super(MLPClassifier, self).__init__()
        self.main = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim * 2, hidden_dim * 4),
            nn.BatchNorm1d(hidden_dim * 4),
            nn.ReLU(inplace=True),

            nn.Linear(hidden_dim * 4, 10)
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.main(x)
    

class PatchEmbedding(nn.Module):
    """
    Splits image into fixed-size patches and linearly projects them.
    Image (B, C, H, W) → Tokens (B, N, D)
    """
    def __init__(self, image_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        assert image_size % patch_size == 0, "Image size must be divisible by patch size."

        self.num_patches = (image_size // patch_size) ** 2
        self.patch_size  = patch_size

        # A single Conv2d with kernel = stride = patch_size acts as the linear projection
        self.projection = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.projection(x)          # (B, D, H/P, W/P)
        x = rearrange(x, 'b d h w -> b (h w) d')  # (B, N, D)
        return x

class PositionalEmbedding(nn.Module):
    """
    Learnable 1-D positional embedding added to patch tokens + [CLS] token.
    Shape: (1, N+1, D)
    """
    def __init__(self, num_patches, embed_dim, dropout=0.0):
        super().__init__()
        # [CLS] token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        # One position per patch + one for [CLS]
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, embed_dim))
        self.dropout   = nn.Dropout(dropout)

    def forward(self, x):
        B = x.shape[0]
        # Expand [CLS] and prepend
        cls = repeat(self.cls_token, '1 1 d -> b 1 d', b=B)
        x   = torch.cat([cls, x], dim=1)        # (B, N+1, D)
        x   = x + self.pos_embed                # broadcast over batch
        return self.dropout(x)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim=768, num_heads=12, attn_dropout=0.0):
        super().__init__()
        assert embed_dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim  = embed_dim // num_heads
        self.scale     = self.head_dim ** -0.5

        self.qkv     = nn.Linear(embed_dim, embed_dim * 3, bias=False)
        self.proj    = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, x):
        B, N, D = x.shape
        # Project to Q, K, V
        qkv = self.qkv(x)                              # (B, N, 3D)
        qkv = rearrange(qkv, 'b n (three h d) -> three b h n d',
                        three=3, h=self.num_heads)      # (3, B, H, N, d)
        q, k, v = qkv.unbind(0)                        # each: (B, H, N, d)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, H, N, N)
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        out = attn @ v                                  # (B, H, N, d)
        out = rearrange(out, 'b h n d -> b n (h d)')   # (B, N, D)
        return self.proj(out)

class MLP(nn.Module):
    def __init__(self, embed_dim, mlp_ratio=4, dropout=0.0):
        super().__init__()
        hidden = int(embed_dim * mlp_ratio)
        self.net = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4,
                 attn_dropout=0.0, mlp_dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn  = MultiHeadSelfAttention(embed_dim, num_heads, attn_dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp   = MLP(embed_dim, mlp_ratio, mlp_dropout)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))   # residual + attention
        x = x + self.mlp(self.norm2(x))    # residual + MLP
        return x

class ViT(nn.Module):
    """
    Vision Transformer (ViT-Base by default).

    Args:
        image_size   : Input image resolution (H = W).
        patch_size   : Size of each square patch.
        in_channels  : Number of input channels (3 for RGB).
        num_classes  : Number of output classes.
        embed_dim    : Token embedding dimension.
        depth        : Number of Transformer blocks.
        num_heads    : Number of attention heads.
        mlp_ratio    : Hidden-dim multiplier in MLP.
        dropout      : Dropout rate for positional embedding.
        attn_dropout : Dropout rate inside attention.
        mlp_dropout  : Dropout rate inside MLP.
    """
    def __init__(
        self,
        image_size=28,
        patch_size=4,
        in_channels=1,
        num_classes=10,
        embed_dim=64,
        depth=3,
        num_heads=4,
        mlp_ratio=4,
        dropout=0.1,
        attn_dropout=0.0,
        mlp_dropout=0.1,
    ):
        super().__init__()

        # --- Patch + positional embedding ---
        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        num_patches      = self.patch_embed.num_patches
        self.pos_embed   = PositionalEmbedding(num_patches, embed_dim, dropout)

        # --- Transformer encoder ---
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_dim, num_heads, mlp_ratio, attn_dropout, mlp_dropout)
            for _ in range(depth)
        ])

        # --- Classification head ---
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.patch_embed(x)   # (B, N, D)
        x = self.pos_embed(x)     # (B, N+1, D)  — adds [CLS] + pos embed
        x = self.blocks(x)        # (B, N+1, D)
        x = self.norm(x)
        cls_token = x[:, 0]       # (B, D)  — take [CLS] representation
        return self.head(cls_token)



class Generator(nn.Module):
    def __init__(self, nz, ngf, nc=1, n_classes=10):  # Default nc=1 for grayscale output, n_classes=10
        super(Generator, self).__init__()
        self.nz = nz
        self.n_classes = n_classes

        # Define the embedding layer for class matrix diagonal
        self.embedding = nn.Linear(n_classes, nz)

        # Adjust layers before concatenation to take nz*2 channels
        self.layers_before_concat = nn.Sequential(
            nn.ConvTranspose2d(nz * 2, ngf, 4, 1, 0),  # Adjusted input channels to nz*2
            nn.BatchNorm2d(ngf),
            #nn.Dropout2d(0.1),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf, ngf * 2, 4, 1, 0),
            nn.BatchNorm2d(ngf * 2),
            #nn.Dropout2d(0.1),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 2, ngf * 4, 4, 1, 0),
            nn.BatchNorm2d(ngf * 4),
            #nn.Dropout2d(0.1),
            nn.ReLU(True),
        )

        # Layers after concatenation remain the same
        self.layers_after_concat = nn.Sequential(
            nn.ConvTranspose2d(ngf * 4 + 1, ngf * 8, 4, 1, 1),
            nn.BatchNorm2d(ngf * 8),
            nn.Dropout2d(0.1),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 8, ngf * 4, 4, 1, 1),
            nn.BatchNorm2d(ngf * 4),
            nn.Dropout2d(0.1),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 4, ngf * 2, 4, 2, 1),
            nn.BatchNorm2d(ngf * 2),
            nn.Dropout2d(0.1),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf * 2, ngf, 4, 1, 0),
            nn.BatchNorm2d(ngf),
            nn.Dropout2d(0.1),
            nn.ReLU(True),

            nn.ConvTranspose2d(ngf, nc, 4, 1, 1),
            nn.Tanh(),
        )

    def forward(self, latent_vector, conditioning_vector):
        # Get the argmax of the conditioning vector
        argmax_index = torch.argmax(conditioning_vector, dim=1)

        # Create a class matrix based on the argmax index
        class_matrix = torch.zeros((latent_vector.size(0), self.n_classes, self.n_classes)).to(latent_vector.device)
        for i, idx in enumerate(argmax_index):
            class_matrix[i, idx, :] = 1
            class_matrix[i, :, idx] = 1

        # Map the conditioning vector to nz dimensions
        embedding_vector = self.embedding(conditioning_vector).unsqueeze(2).unsqueeze(3)

        # Concatenate the latent vector with the conditioned input
        concat1 = torch.cat([latent_vector, embedding_vector], dim=1)

        # Pass the combined input through the layers before concatenation
        upsample1 = self.layers_before_concat(concat1)

        # Ensure class_matrix has the correct shape for concatenation
        class_matrix = class_matrix.unsqueeze(1)

        # Concatenate the upsampled noise with the class matrix
        concat2 = torch.cat([upsample1, class_matrix], dim=1)

        # Pass through the layers after concatenation to generate the output
        upsample2 = self.layers_after_concat(concat2)

        return upsample2
    

def get_model(classifier:str, generator:str, config:Config):
    if classifier == 'cnn':
        csf = CNNClassifier(nc=config.nc, ncf=config.ncf)
    elif classifier == 'mlp':
        csf = MLPClassifier(input_dim=config.input_dim, hidden_dim=config.hidden_dim)
    elif classifier == 'vit':
        csf = ViT(image_size=config.image_size, patch_size=config.patch_size, num_classes=config.num_classes, dim=config.dim, depth=config.depth, heads=config.heads, mlp_dim=config.mlp_dim, channels=config.channels, dim_head=config.dim_head, dropout=config.dropout, emb_dropout=config.emb_dropout, pool=config.pool)
    else:
        raise ValueError("Invalid classifier choice. Choose from 'cnn', 'mlp', or 'vit'.")

    if generator == 'standard':
        gen = Generator(nz=config.nz, ngf=config.ngf, nc=config.nc, n_classes=config.n_classes)
    elif generator == 'diagonal':
        gen = Generator(nz=config.nz, ngf=config.ngf, nc=config.nc, n_classes=config.n_classes, diagonal=True)
    else:
        raise ValueError("Invalid generator choice. Choose from 'standard' or 'diagonal'.")

    return csf, gen



if __name__ == "__main__":
    # Example usage:
    nz = 100
    ngf = 64
    nc = 1
    n_classes = 10
    ncf = 64

    # Instantiate the generator and classifier
    gen = Generator(nz, ngf, nc, n_classes)
    csf = MLPClassifier(input_dim=28*28, hidden_dim=128)

    # Random latent vector
    latent_vector = torch.randn((5, nz,1,1))

    # Define the conditioning random vector
    n_dim_random_vector = torch.randn((5, n_classes))
    print("Random vector:", n_dim_random_vector)

    # Apply softmax to the random vector
    conditioning_vector = F.softmax(n_dim_random_vector, dim=1)
    print("Softmaxed vector:", conditioning_vector)

    # Generate image
    generated_image = gen(latent_vector, conditioning_vector)
    print("Generated image shape:", generated_image.shape)

    # Pass the generated image through the classifier
    classifier_output = csf(generated_image)
    print("Classifier output shape:", classifier_output.shape)

    # Instantiate models
    from torch.cuda import is_available
    device = torch.device("cuda" if is_available() else "cpu")
    cnn_model = CNNClassifier(nc=1, ncf=32).to(device)
    mlp_model = MLPClassifier(input_dim=28*28, hidden_dim=128).to(device)
    vit_model = ViT(image_size=28, patch_size=4, num_classes=10, channels=1, dim=64, depth=2, heads=4, mlp_dim=64).to(device)

    # Print model summaries
    print("=== CNN ===")
    summary(cnn_model, (1, 28, 28))
    print("\n=== MLP ===")
    summary(mlp_model, (1, 28, 28))
    print("\n=== ViT ===")
    summary(vit_model, (1, 28, 28))
