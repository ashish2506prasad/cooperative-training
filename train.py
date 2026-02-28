import os
import cv2
import glob
from PIL import Image
from tqdm import tqdm

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
import torch.nn.functional as F
from scipy import linalg
from torchvision.models import inception_v3, Inception_V3_Weights

from config import ConfigModel
from utils import *
from loss import *
from model import get_model
from fid import *


criterion       = nn.CrossEntropyLoss()
recon_criterion = nn.CrossEntropyLoss()


def test(model, test_loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs        = model(inputs)
            _, predicted   = torch.max(outputs.data, 1)
            total         += labels.size(0)
            correct       += (predicted == labels).sum().item()
    return correct / total


def train_cooperative_model(
    config:       ConfigModel,
    device:       str  = 'cuda',
    train_loader  = None,
    test_loader   = None,
    real_stats_cache: str = "real_stats.npz",   # path to cache real Inception stats
    fid_n_samples: int   = 1000,                # how many fake images to use for FID
):
    """
    Cooperative training of classifier + generator.
    At every validation step (every 20 epochs):
      • Classifier accuracy  is evaluated on the test DataLoader.
      • FID score            is evaluated for the generator.
    """

    use_hooks = (config.cosine_sim_weight > 0) or (config.orth_weight > 0)

    # ── Models ────────────────────────────────
    csf, gen = get_model(classifier=config.classifier, generator=config.generator, config=config)
    csf, gen = csf.to(device), gen.to(device)

    # ── Optimizers ────────────────────────────
    csf_optimizer = optim.Adam(csf.parameters(),  lr=config.lr_csf)
    gen_optimizer = optim.AdamW(gen.parameters(), lr=config.lr_gen, weight_decay=0.0)

    # ── Schedulers ────────────────────────────
    gen_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        gen_optimizer, T_max=config.gen_T_max, eta_min=config.eta_min
    )

    # ── Losses ────────────────────────────────
    criterion       = nn.CrossEntropyLoss()
    recon_criterion = nn.CrossEntropyLoss() if config.grad_weight > 0 else None

    # ── Fixed noise for monitoring & FID ──────
    fixed_noise, fixed_input_pdf = generate_ordered_one_hot_noise(
        fid_n_samples, config.n_classes, config.nz
    )
    fixed_noise      = fixed_noise.to(device)
    fixed_input_pdf  = fixed_input_pdf.to(device)

    # Separate smaller fixed set just for image saving (100 images)
    vis_noise   = fixed_noise[:100]
    vis_pdf     = fixed_input_pdf[:100]

    # ── Inception extractor + real stats ──────
    print("[FID] Initialising Inception-v3 …")
    inception = InceptionFeatureExtractor(device)
    real_mu, real_cov = cache_real_stats(inception, test_loader, cache_path=real_stats_cache)

    # ── Metrics tracking ──────────────────────
    best_test_accuracy = 0.0
    best_fid           = float("inf")
    best_model_state   = None
    history = {
        "train_acc":  [],
        "test_acc":   [],
        "test_loss":  [],
        "fid":        [],
        "epochs":     [],
    }

    # ─────────────────────────────────────────
    # Training loop
    # ─────────────────────────────────────────
    # past weights for adaptive weighing of losses
    past_var_loss = 1.0
    past_kld = 1.0
    past_pix_loss = 1.0
    past_grad_loss = 1.0
    past_perturbation_entropy = 1.0
    past_perturbed_kl_div = 1.0
    past_cosine_sim = 1.0
    past_orth_loss = 1.0
    for epoch in range(config.num_epochs):

        for i, (real_imgs, real_labels) in enumerate(train_loader):
            csf.train()
            real_imgs, real_labels = real_imgs.to(device), real_labels.to(device)
            B = real_imgs.size(0)

            # 1) Classifier step on real data
            csf_optimizer.zero_grad()
            logits_real = csf(real_imgs)
            csf_loss    = criterion(logits_real, real_labels)
            csf_loss.backward()
            csf_optimizer.step()

            # 2) Generator step
            gen_optimizer.zero_grad()

            rand_labels = torch.randint(0, config.n_classes, (B,), device=device)
            input_pdf   = F.one_hot(rand_labels, num_classes=config.n_classes).float()
            noise       = torch.randn(B, config.nz, 1, 1, device=device) # for generator input

            gen.train()
            gen_images = gen(noise, input_pdf)

            # Initialise optional losses
            var_loss             = torch.tensor(0.0, device=device)
            pix_loss             = torch.tensor(0.0, device=device)
            grad_loss            = torch.tensor(0.0, device=device)
            perturbation_entropy = torch.tensor(0.0, device=device)
            perturbed_kl_div     = torch.tensor(0.0, device=device)
            cosine_sim           = torch.tensor(0.0, device=device)
            orth_loss            = torch.tensor(0.0, device=device)

            if config.var_weight > 0:
                var_loss = total_variation_loss(gen_images) * epoch

            if config.pix_weight > 0:
                pix_loss = pixel_range_loss(gen_images)

            if config.grad_weight > 0:
                grad_loss = gradient_minimization_loss(csf, gen_images, rand_labels, recon_criterion)

            # Perturbation losses
            perturbed_pdf = None
            if config.perturbation_entropy_weight > 0 or config.perturbed_kl_div_weight > 0:
                perturbed_images  = add_linf_perturbation(gen_images, config.perturbation_bound)
                csf_outputs_pert  = csf(perturbed_images)
                perturbed_pdf     = F.softmax(csf_outputs_pert, dim=1)

                if config.perturbation_entropy_weight > 0:
                    perturbation_entropy = criterion(csf_outputs_pert, rand_labels)
                if config.perturbed_kl_div_weight > 0:
                    perturbed_kl_div = kl_divergence(perturbed_pdf, input_pdf)

            # Feature hooks
            hook0 = hook1 = None
            if use_hooks and hasattr(csf, 'main'):
                hook0 = csf.main[9].register_forward_hook(hook_function0)
                hook1 = csf.main[7].register_forward_hook(hook_function1)

            csf_outputs = csf(gen_images)
            output_pdf  = F.softmax(csf_outputs, dim=1)

            ce_loss = criterion(csf_outputs, rand_labels)
            kld     = kl_divergence(output_pdf, input_pdf)

            if use_hooks and len(features0) > 0 and len(features1) > 0:
                if config.cosine_sim_weight > 0:
                    cosine_sim = (cosine_similarity_loss(features0[0]) +
                                  cosine_similarity_loss(features1[0]))
                if config.orth_weight > 0:
                    orth_loss  = (feature_orthogonality_loss(features0[0]) +
                                  feature_orthogonality_loss(features1[0]))

            gen_loss = (
                config.ce_weight                   * ce_loss +
                config.kld_weight                  * kld +
                config.grad_weight                 * grad_loss +
                config.var_weight                  * var_loss +
                config.perturbation_entropy_weight * perturbation_entropy +
                config.perturbed_kl_div_weight     * perturbed_kl_div +
                config.pix_weight                  * pix_loss +
                config.cosine_sim_weight           * cosine_sim +
                config.orth_weight                 * orth_loss
            )
            past_grad_loss = grad_loss.item()
            past_var_loss = var_loss.item() if config.var_weight > 0 else 0
            past_perturbation_entropy = perturbation_entropy.item() if config.perturbation_entropy_weight > 0 else 0
            past_perturbed_kl_div = perturbed_kl_div.item() if config.perturbed_kl_div_weight > 0 else 0
            past_orth_loss = orth_loss.item() if config.orth_weight > 0 else 0
            past_cosine_sim = cosine_sim.item() if config.cosine_sim_weight > 0 else 0
            past_pix_loss = pix_loss.item() if config.pix_weight > 0 else 0
            past_kld = kld.item() if config.kld_weight > 0 else 0

            gen_loss.backward()
            gen_optimizer.step()

            if hook0 is not None: hook0.remove()
            if hook1 is not None: hook1.remove()


            # Batch metrics
            with torch.no_grad():
                acc_clean = (output_pdf.argmax(dim=1) == rand_labels).float().mean()
                acc_pert  = (
                    (perturbed_pdf.argmax(dim=1) == rand_labels).float().mean()
                    if perturbed_pdf is not None
                    else torch.tensor(0.0, device=device)
                )

            # Batch-level progress print
            if epoch % 20 == 0:
                current_gen_lr = gen_scheduler.get_last_lr()[0]
                log_str  = (f"[Epoch {epoch+1}/{config.num_epochs}] "
                            f"[Batch {i+1}/{len(train_loader)}] ")
                log_str += (f"CSF: {csf_loss.item():.3f} | GEN: {gen_loss.item():.3f} | "
                            f"CE: {ce_loss.item():.3f} | KLD: {kld.item():.3f} | ")

                if config.grad_weight > 0:
                    log_str += f"GL: {grad_loss.item():.3f} | "
                if config.var_weight > 0:
                    log_str += f"VL: {(var_loss.item()/(epoch+1)):.3f} | "
                if config.perturbation_entropy_weight > 0:
                    log_str += f"PE: {perturbation_entropy.item():.3f} | "
                if config.perturbed_kl_div_weight > 0:
                    log_str += f"PKLD: {perturbed_kl_div.item():.3f} | "
                if config.orth_weight > 0:
                    log_str += f"OL: {orth_loss.item():.3f} | "
                if config.cosine_sim_weight > 0:
                    log_str += f"CSim: {cosine_sim.item():.3f} | "
                if config.pix_weight > 0:
                    log_str += f"Pix: {pix_loss.item():.3f} | "

                log_str += f"AccC: {acc_clean.item():.3f} | "
                if perturbed_pdf is not None:
                    log_str += f"AccP: {acc_pert.item():.3f} | "
                log_str += f"LR_GEN: {current_gen_lr:.2e}"
                print(log_str)

        # ── Step schedulers ───────────────────
        gen_scheduler.step()

        # ─────────────────────────────────────
        # Validation step  (every 20 epochs)
        # ─────────────────────────────────────
        if epoch % 20 == 0:

            # ── Train accuracy ────────────────────
            csf.eval()
            correct, total = 0, 0
            with torch.no_grad():
                for inputs, labels in train_loader:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs        = csf(inputs)
                    _, predicted   = torch.max(outputs.data, 1)
                    total         += labels.size(0)
                    correct       += (predicted == labels).sum().item()
            train_acc = correct / total

            # ── (a) Classifier accuracy on test set ──
            test_loss, test_acc = test(csf, test_loader, device)

            # ── (b) FID score for generator ───────────
            fid_score = compute_fid(
                inception   = inception,
                gen         = gen,
                fixed_noise = fixed_noise,
                fixed_pdf   = fixed_input_pdf,
                real_mu     = real_mu,
                real_cov    = real_cov,
                device      = device,
            )

            # ── Log ───────────────────────────────────
            print(
                f"\n{'─'*70}\n"
                f"  Epoch {epoch+1:>4}/{config.num_epochs}"
                f"  |  Train Acc : {train_acc:.4f}"
                f"  |  Test Acc  : {test_acc:.4f}"
                f"  |  Test Loss : {test_loss:.4f}"
                f"  |  FID       : {fid_score:.2f}"
                f"\n{'─'*70}"
            )

            # ── Track history ─────────────────────────
            history["epochs"].append(epoch + 1)
            history["train_acc"].append(train_acc)
            history["test_acc"].append(test_acc)
            history["test_loss"].append(test_loss)
            history["fid"].append(fid_score)

            # ── Save best classifier ──────────────────
            if test_acc > best_test_accuracy:
                best_test_accuracy = test_acc
                best_model_state   = csf.state_dict()
                print(f"  ✅ New best classifier  → Test Acc: {best_test_accuracy:.4f}")

            # ── Save best generator ───────────────────
            if fid_score < best_fid:
                best_fid = fid_score
                torch.save(gen.state_dict(), config.model_save_path.replace(".pt", "_gen_best.pt"))
                print(f"  ✅ New best generator   → FID: {best_fid:.2f}")

            # ── Save visualisation grid ───────────────
            gen.eval()
            with torch.no_grad():
                vis_images = gen(vis_noise, vis_pdf)
            vutils.save_image(
                vis_images, f"MNIST-Coop/image_{epoch+1}.png",
                nrow=10, normalize=True
            )

        if epoch % 100 == 0:
            gen.eval()
            with torch.no_grad():
                fixed_gen_images = gen(vis_noise, vis_pdf)
            plot_generated_grid(
                fixed_gen_images, nrow=10, title=f"Epoch {epoch+1} – Generated Images"
            )

    # ── Save best classifier ──────────────────
    if best_model_state is not None:
        torch.save(best_model_state, config.model_save_path)
        print(
            f"\n✅ Best classifier saved to '{config.model_save_path}' "
            f"(Test Acc: {best_test_accuracy:.4f})"
        )
    else:
        print("⚠️  No classifier state was saved.")

    # ── Plot training curves ──────────────────
    _plot_history(history)

    return csf, gen, best_test_accuracy, best_fid, history


def _plot_history(history: dict):
    if not history["epochs"]:
        return

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    epochs = history["epochs"]

    axes[0].plot(epochs, history["train_acc"], label="Train Acc")
    axes[0].plot(epochs, history["test_acc"],  label="Test Acc")
    axes[0].set_title("Classifier Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history["test_loss"], color="orange", label="Test Loss")
    axes[1].set_title("Classifier Test Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(epochs, history["fid"], color="green", label="FID Score")
    axes[2].set_title("Generator FID Score")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("FID ↓")
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    os.makedirs("MNIST-Coop", exist_ok=True)
    plt.savefig("MNIST-Coop/training_curves.png", dpi=150)
    plt.show()
    print("[Plot] Training curves saved to MNIST-Coop/training_curves.png")

if __name__ == "__main__":

    import os
    import cv2
    import glob
    from PIL import Image
    from tqdm import tqdm

    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.preprocessing import MinMaxScaler

    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torchvision.utils as vutils
    import torch.nn.functional as F
    from torchvision import transforms, datasets
    import torchvision.transforms.functional as TF
    from config import ConfigModel as Config


    os.makedirs("MNIST-Coop", exist_ok=True)

    # Set device (CPU or GPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device

    # Define data transformations - Note: Fashion-MNIST has different normalization values
    # Fashion-MNIST typical mean and std (you can calculate or use common values)
    fmnist_mean = 0.2860
    fmnist_std = 0.3530
    batch_size = 512

    # Define data transformations for training and testing
    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize(28),
        transforms.ToTensor(),
        transforms.Normalize((fmnist_mean,), (fmnist_std,))
    ])

    test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize(28),
        transforms.ToTensor(),
        transforms.Normalize((fmnist_mean,), (fmnist_std,))
    ])

    # Load full training dataset - CHANGE: MNIST to FashionMNIST
    train_dataset = datasets.MNIST(root='./data', train=True, transform=train_transform, download=True)

    # Loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)

    # CHANGE: MNIST to FashionMNIST for test dataset
    test_dataset = datasets.FashionMNIST(root='./data', train=False, transform=test_transform, download=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True)

    print("Training Dataset:")
    print(f"  Size: {len(train_dataset)}")
    print(f"  Shape: {next(iter(train_loader))[0].shape}")
    print(f"  Batch Size: {train_loader.batch_size}")

    print("\nTesting Dataset:")
    print(f"  Size: {len(test_dataset)}")
    print(f"  Shape: {next(iter(test_loader))[0].shape}")
    print(f"  Batch Size: {test_loader.batch_size}")

    config = Config(
        n_classes= 10,
        nc= 1,          
        ncf = 48,        
        nz = 100,        
        ngf = 48,        
        lr_csf = 1e-5,   
        lr_gen = 1e-5,   
        num_epochs = 60, 
        perturbation_bound = 1.75, 
        print_interval = 20,  
        csf_T_max = 200,   
        gen_T_max = 2000,  
        eta_min = 1e-6,    
        ce_weight = 0,                   
        kld_weight = .50,                   
        grad_weight = 0,                    
        var_weight = 0,                     
        perturbation_entropy_weight = 0,    
        perturbed_kl_div_weight = 0,        
        pix_weight = 0,                     
        cosine_sim_weight = 1,              
        orth_weight = 0,                    
        use_hooks = None,      
        save_images = True,    
        image_save_interval = 10, 
        model_save_path = 'mnist_coop_perturbation_stability.pth', 
        device = 'cuda' if torch.cuda.is_available() else 'cpu',
        classifier = 'cnn',
        generator = 'standard',
    )

    train_cooperative_model(
        config=config,
        train_loader   = train_loader,
        test_loader    = test_loader,
        real_stats_cache="mnist_real_stats.npz",
        fid_n_samples=1000,
    )




