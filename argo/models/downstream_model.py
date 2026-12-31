import math
import os
import random
from contextlib import nullcontext
from copy import deepcopy

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score


# ─────────────────────────────────────────────────────────────────────────────
# TorchCIFARClassifier — handles image classifiers
# ─────────────────────────────────────────────────────────────────────────────
class TorchCIFARClassifier:
    """
    End-to-end PyTorch classifier for CIFAR-style image tensors.

    Backbones:
      - resnet50_pretrained: ImageNet-pretrained torchvision ResNet50, full fine-tuning.
        CIFAR images are resized to 224x224 and normalized with ImageNet mean/std.
      - resnet18_pretrained: ImageNet-pretrained torchvision ResNet18, full fine-tuning.
        CIFAR images are resized to 224x224 and normalized with ImageNet mean/std.
      - cifar_resnet18: small CIFAR-style ResNet18 trained from scratch on 32x32 images.
      - labelwave_resnet18: LabelWave official ResNet-18 (same as Figure 3 Dirty/DSS).
      - mobilenet_v2: MobileNetV2 trained from scratch for CIFAR at native 32x32 resolution.

    GPU support:
      - device='auto' uses CUDA when available, otherwise CPU.
      - device='cuda' forces CUDA and raises a clear error if CUDA is unavailable.
      - inputs/labels/model/loss all move to the same device.
      - DataLoader uses pin_memory when CUDA is active.
    """

    def __init__(
        self,
        random_state=42,
        epochs=30,
        batch_size=128,
        lr=0.003,
        weight_decay=5e-4,
        num_workers=0,
        device="auto",
        use_amp=True,
        verbose=True,
        backbone="resnet50_pretrained",
        resnet_layers=(2, 2, 2, 2),
        width_multiplier=1.0,
    ):
        self.random_state = random_state
        self.resnet_layers = tuple(int(x) for x in resnet_layers)
        self.width_multiplier = float(width_multiplier)
        self.epochs = int(os.environ.get("ARGO_IMAGE_EPOCHS", epochs))
        self.batch_size = int(os.environ.get("ARGO_IMAGE_BATCH_SIZE", batch_size))
        self.lr = float(os.environ.get("ARGO_IMAGE_LR", lr))
        self.weight_decay = float(weight_decay)
        self.num_workers = int(os.environ.get("ARGO_IMAGE_NUM_WORKERS", num_workers))
        self.device = os.environ.get("ARGO_DEVICE", device)
        self.use_amp = bool(use_amp)
        self.verbose = bool(verbose)
        self.backbone = str(os.environ.get("ARGO_IMAGE_BACKBONE", backbone)).lower()
        self.model = None
        self.n_classes_ = None
        self.device_ = None

    def _import_torch(self):
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
            from torch.utils.data import DataLoader, TensorDataset
        except Exception as exc:
            raise ImportError(
                "CIFAR10 end-to-end training requires torch. "
                "Install with: pip install torch torchvision"
            ) from exc
        return torch, nn, F, DataLoader, TensorDataset

    def _resolve_device(self, torch):
        requested = str(self.device or "auto").lower()
        if requested in {"auto", "gpu"}:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "You requested CUDA/GPU, but torch.cuda.is_available() is False. "
                    "Install a CUDA-enabled PyTorch build and NVIDIA driver, or run with --device cpu."
                )
            return torch.device(requested)
        return torch.device("cpu")

    def _prepare_x(self, X):
        X = np.asarray(X)
        if X.ndim == 2 and X.shape[1] == 3072:
            X = X.reshape(-1, 3, 32, 32)
        elif X.ndim == 4 and X.shape[-1] == 3:
            X = X.transpose(0, 3, 1, 2)
        elif X.ndim == 4 and X.shape[1] == 3:
            pass
        else:
            raise ValueError(
                f"Image model expects CIFAR images with shape (N,3,32,32), "
                f"(N,32,32,3), or flattened 3072; got {X.shape}."
            )
        original_dtype = X.dtype
        X = X.astype("float32", copy=False)
        X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=0.0)

        # Robust image scaling:
        # - uint8 / 0..255 images should be divided by 255.
        # - already-normalized [0, 1] images with a few noisy pixels above 1
        #   should be clipped, not divided by 255.
        xmax = float(np.nanmax(X)) if X.size else 0.0
        if np.issubdtype(original_dtype, np.integer) or xmax > 10.0:
            X = X / 255.0
        X = np.clip(X, 0.0, 1.0)
        return np.ascontiguousarray(X)

    def _is_resnet50_pretrained(self):
        return self.backbone in {"resnet50_pretrained", "pretrained_resnet50", "resnet50", "imagenet_resnet50"}

    def _is_pretrained_resnet18(self):
        return self.backbone in {"resnet18_pretrained", "pretrained_resnet18", "resnet18", "imagenet_resnet18"}

    def _make_pretrained_resnet50(self, n_classes):
        torch, nn, F, _, _ = self._import_torch()
        try:
            from torchvision.models import ResNet50_Weights, resnet50
        except Exception as exc:
            raise ImportError(
                "The resnet50_pretrained backbone requires torchvision. "
                "Install a torchvision build that matches your PyTorch/CUDA version, or run with "
                "--image-backbone cifar_resnet18."
            ) from exc

        try:
            weights = ResNet50_Weights.DEFAULT
            model = resnet50(weights=weights)
        except TypeError:
            # Older torchvision API.
            model = resnet50(pretrained=True)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load ImageNet-pretrained ResNet50 weights. The first run may need internet "
                "access to download torchvision's ResNet50 checkpoint. If the machine is offline, either "
                "pre-download the checkpoint into the torch cache or run with --image-backbone cifar_resnet18."
            ) from exc

        model.fc = nn.Linear(model.fc.in_features, n_classes)

        # Option A = full end-to-end fine-tuning, not frozen embedding.
        for p in model.parameters():
            p.requires_grad = True
        return model

    def _make_pretrained_resnet18(self, n_classes):
        torch, nn, F, _, _ = self._import_torch()
        try:
            from torchvision.models import ResNet18_Weights, resnet18
        except Exception as exc:
            raise ImportError(
                "The resnet18_pretrained backbone requires torchvision. "
                "Install a torchvision build that matches your PyTorch/CUDA version, or run with "
                "--image-backbone cifar_resnet18."
            ) from exc

        try:
            weights = ResNet18_Weights.DEFAULT
            model = resnet18(weights=weights)
        except TypeError:
            model = resnet18(pretrained=True)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load ImageNet-pretrained ResNet18 weights. The first run may need internet "
                "access to download torchvision's ResNet18 checkpoint. If the machine is offline, either "
                "pre-download the checkpoint into the torch cache or run with --image-backbone cifar_resnet18."
            ) from exc

        model.fc = nn.Linear(model.fc.in_features, n_classes)

        for p in model.parameters():
            p.requires_grad = True
        return model

    def _make_cifar_resnet18(self, n_classes):
        torch, nn, F, _, _ = self._import_torch()

        class BasicBlock(nn.Module):
            expansion = 1

            def __init__(self, in_planes, planes, stride=1):
                super().__init__()
                self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(planes)
                self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
                self.bn2 = nn.BatchNorm2d(planes)
                self.shortcut = nn.Sequential()
                if stride != 1 or in_planes != planes:
                    self.shortcut = nn.Sequential(
                        nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                        nn.BatchNorm2d(planes),
                    )

            def forward(self, x):
                out = F.relu(self.bn1(self.conv1(x)))
                out = self.bn2(self.conv2(out))
                out = out + self.shortcut(x)
                return F.relu(out)

        class CIFARResNet18(nn.Module):
            def __init__(self, num_classes):
                super().__init__()
                self.in_planes = 64
                self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
                self.bn1 = nn.BatchNorm2d(64)
                self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1)
                self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2)
                self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2)
                self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2)
                self.fc = nn.Linear(512, num_classes)

            def _make_layer(self, block, planes, blocks, stride):
                strides = [stride] + [1] * (blocks - 1)
                layers = []
                for s in strides:
                    layers.append(block(self.in_planes, planes, s))
                    self.in_planes = planes * block.expansion
                return nn.Sequential(*layers)

            def forward(self, x):
                out = F.relu(self.bn1(self.conv1(x)))
                out = self.layer1(out)
                out = self.layer2(out)
                out = self.layer3(out)
                out = self.layer4(out)
                out = F.avg_pool2d(out, 4)
                out = out.view(out.size(0), -1)
                return self.fc(out)

        return CIFARResNet18(n_classes)

    def _is_cifar_light_resnet(self):
        return self.backbone in {
            "cifar_light_resnet",
            "light_resnet",
            "lightweight_resnet",
        }

    def _make_cifar_light_resnet(self, n_classes):
        from argo.models.lightweight_resnet import build_lightweight_resnet

        return build_lightweight_resnet(
            num_classes=n_classes,
            layers=self.resnet_layers,
            width_multiplier=self.width_multiplier,
        )

    def _is_labelwave_resnet18(self):
        return self.backbone in {
            "labelwave_resnet18", "labelwave", "lw_resnet18", "resnet18_labelwave",
        }

    def _make_labelwave_resnet18(self, n_classes):
        import importlib.util
        from pathlib import Path

        torch, nn, F, _, _ = self._import_torch()
        source = Path(
            "/home/extra_home/weijun/image_noise_benchmark_v1/sources/"
            "LabelWave_official/LabelWave/resnet.py"
        )
        spec = importlib.util.spec_from_file_location("labelwave_resnet_argo", source)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        model = module.ResNet18(n_classes)
        model.fc = model.linear
        return model

    def _head_out_features(self):
        if self.model is None:
            return int(self.n_classes_ or 100)
        if hasattr(self.model, "fc") and hasattr(self.model.fc, "out_features"):
            return int(self.model.fc.out_features)
        if hasattr(self.model, "linear") and hasattr(self.model.linear, "out_features"):
            return int(self.model.linear.out_features)
        return int(self.n_classes_ or 100)

    def _is_mobilenet_v2(self):
        return self.backbone in {"mobilenet_v2", "mobilenetv2", "cifar_mobilenet_v2"}

    def _make_mobilenet_v2(self, n_classes):
        torch, nn, _, _, _ = self._import_torch()
        try:
            from torchvision.models import mobilenet_v2
        except Exception as exc:
            raise ImportError("The mobilenet_v2 backbone requires torchvision.") from exc
        try:
            model = mobilenet_v2(weights=None)
        except TypeError:
            model = mobilenet_v2(pretrained=False)
        # CIFAR images are 32x32; keep the first feature map at full resolution.
        model.features[0][0].stride = (1, 1)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)
        for parameter in model.parameters():
            parameter.requires_grad = True
        return model

    def _make_model(self, n_classes):
        if self._is_resnet50_pretrained():
            return self._make_pretrained_resnet50(n_classes)
        if self._is_pretrained_resnet18():
            return self._make_pretrained_resnet18(n_classes)
        if self._is_mobilenet_v2():
            return self._make_mobilenet_v2(n_classes)
        if self._is_labelwave_resnet18():
            return self._make_labelwave_resnet18(n_classes)
        if self.backbone in {"cifar_resnet18", "resnet18_cifar", "cifar18"}:
            return self._make_cifar_resnet18(n_classes)
        if self._is_cifar_light_resnet():
            return self._make_cifar_light_resnet(n_classes)
        raise ValueError(
            f"Unknown image backbone '{self.backbone}'. Supported: "
            "resnet50_pretrained, resnet18_pretrained, cifar_resnet18, cifar_light_resnet, "
            "mobilenet_v2, labelwave_resnet18."
        )

    def _augment_batch(self, xb, torch):
        mask = torch.rand(xb.size(0), device=xb.device) < 0.5
        xb = xb.clone()
        xb[mask] = torch.flip(xb[mask], dims=[3])

        xb = torch.nn.functional.pad(xb, (4, 4, 4, 4), mode="reflect")
        n = xb.size(0)
        tops = torch.randint(0, 9, (n,), device=xb.device)
        lefts = torch.randint(0, 9, (n,), device=xb.device)
        cropped = [xb[i:i + 1, :, int(tops[i]):int(tops[i]) + 32, int(lefts[i]):int(lefts[i]) + 32] for i in range(n)]
        return torch.cat(cropped, dim=0)

    def _normalize_cifar(self, xb, torch):
        if int(self.n_classes_ or 10) >= 100:
            mean = torch.tensor([0.5071, 0.4867, 0.4408], device=xb.device).view(1, 3, 1, 1)
            std = torch.tensor([0.2675, 0.2565, 0.2761], device=xb.device).view(1, 3, 1, 1)
        else:
            mean = torch.tensor([0.4914, 0.4822, 0.4465], device=xb.device).view(1, 3, 1, 1)
            std = torch.tensor([0.2470, 0.2435, 0.2616], device=xb.device).view(1, 3, 1, 1)
        return (xb - mean) / std

    def _normalize_imagenet(self, xb, torch):
        mean = torch.tensor([0.485, 0.456, 0.406], device=xb.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=xb.device).view(1, 3, 1, 1)
        return (xb - mean) / std

    def _preprocess_batch(self, xb, torch, train=False):
        if train:
            xb = self._augment_batch(xb, torch)

        if self._is_resnet50_pretrained() or self._is_pretrained_resnet18():
            # Keep torchvision's ImageNet ResNet architecture intact.
            # CIFAR10 32x32 images are resized to 224x224 before ImageNet normalization.
            xb = torch.nn.functional.interpolate(
                xb,
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
            )
            return self._normalize_imagenet(xb, torch)

        return self._normalize_cifar(xb, torch)

    def _make_scaler(self, torch, amp_enabled):
        if not amp_enabled:
            return None
        if hasattr(torch, "amp"):
            try:
                return torch.amp.GradScaler("cuda", enabled=True)
            except Exception:
                pass
        return torch.cuda.amp.GradScaler(enabled=True)

    def _autocast_context(self, torch, amp_enabled):
        if not amp_enabled:
            return nullcontext()
        if hasattr(torch, "amp"):
            try:
                return torch.amp.autocast("cuda", enabled=True)
            except TypeError:
                try:
                    return torch.amp.autocast(device_type="cuda", enabled=True)
                except TypeError:
                    pass
        return torch.cuda.amp.autocast(enabled=True)

    def fit(self, X, y):
        torch, nn, F, DataLoader, TensorDataset = self._import_torch()

        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
            torch.backends.cudnn.benchmark = True

        X = self._prepare_x(X)
        y = np.asarray(y, dtype=np.int64)
        # CIFAR-100 needs 100 logits even if a cleaned subset drops a class.
        min_classes = 100 if (
            int(np.max(y)) >= 20
            or self._is_labelwave_resnet18()
            or self._is_cifar_light_resnet()
        ) else 10
        self.n_classes_ = int(max(int(np.max(y)) + 1, min_classes))

        device = self._resolve_device(torch)
        self.device_ = device
        use_cuda = device.type == "cuda"
        self.model = self._make_model(self.n_classes_).to(device)

        if self.verbose:
            dev_name = torch.cuda.get_device_name(device) if use_cuda else "CPU"
            extra = ""
            if self._is_cifar_light_resnet():
                extra = (
                    f" | layers={list(self.resnet_layers)} "
                    f"width_mult={self.width_multiplier:.3g}"
                )
            print(
                f"[TorchCIFARClassifier] device={device} ({dev_name}) | "
                f"backbone={self.backbone} | epochs={self.epochs} "
                f"batch_size={self.batch_size} num_workers={self.num_workers} lr={self.lr}"
                f"{extra}"
            )

        ds = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).long())
        loader = DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=use_cuda,
            persistent_workers=(self.num_workers > 0),
            drop_last=False,
        )

        criterion = nn.CrossEntropyLoss()
        use_paper_sgd = self.epochs >= 150 or self._is_labelwave_resnet18()
        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.lr,
            momentum=0.9,
            weight_decay=self.weight_decay,
            nesterov=not use_paper_sgd,
        )
        if self.epochs >= 150:
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[100, 150], gamma=0.1)
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))
        amp_enabled = bool(self.use_amp and use_cuda)
        scaler = self._make_scaler(torch, amp_enabled)

        for _ in range(self.epochs):
            self.model.train()
            for xb, yb in loader:
                xb = xb.to(device, non_blocking=use_cuda)
                yb = yb.to(device, non_blocking=use_cuda)
                xb = self._preprocess_batch(xb, torch, train=True)

                optimizer.zero_grad(set_to_none=True)
                mixup = float(os.environ.get("ARGO_MIXUP", "0") or 0)
                if mixup > 0 and self.epochs >= 150:
                    lam = float(np.random.beta(mixup, mixup))
                    perm = torch.randperm(xb.size(0), device=device)
                    xb = lam * xb + (1.0 - lam) * xb[perm]
                    y_mix = yb[perm]
                else:
                    lam = 1.0
                    y_mix = yb
                with self._autocast_context(torch, amp_enabled):
                    logits = self.model(xb)
                    loss = lam * criterion(logits, yb) + (1.0 - lam) * criterion(logits, y_mix)

                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            scheduler.step()

        return self

    def fine_tune_delta(
        self,
        added_X=None,
        added_y=None,
        removed_X=None,
        removed_y=None,
        epochs=3,
        lr_factor=0.05,
        lambda_minus=1.0,
        lambda_prox=0.1,
        batch_size=None,
    ):
        """Update the current image classifier with the paper's local Eq. (12).

        This method never reinitializes the network.  Added/corrected samples
        use an ordinary cross-entropy gradient; removed/original samples use a
        reverse gradient; and a proximal term anchors the weights to the
        pre-operation parameters.  Periodic full retraining is orchestrated by
        :class:`ARGOEnv`, not by this local update.
        """
        if self.model is None:
            raise RuntimeError("Cannot differentially fine-tune an unfitted image model.")
        torch, nn, _, DataLoader, TensorDataset = self._import_torch()
        device = self.device_
        use_cuda = getattr(device, "type", str(device)) == "cuda"
        bs = int(batch_size or self.batch_size)

        def make_loader(X, y):
            if X is None or y is None or len(y) == 0:
                return None
            prepared = self._prepare_x(X)
            labels = np.asarray(y, dtype=np.int64)
            return DataLoader(
                TensorDataset(
                    torch.from_numpy(prepared).float(),
                    torch.from_numpy(labels).long(),
                ),
                batch_size=bs,
                shuffle=True,
                num_workers=0,
                pin_memory=use_cuda,
                drop_last=False,
            )

        plus_loader = make_loader(added_X, added_y)
        minus_loader = make_loader(removed_X, removed_y)
        if plus_loader is None and minus_loader is None:
            return self

        anchor = {
            name: parameter.detach().clone()
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }
        optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.lr * float(lr_factor),
            momentum=0.9,
            weight_decay=0.0,
            nesterov=True,
        )
        criterion = nn.CrossEntropyLoss()
        amp_enabled = bool(self.use_amp and use_cuda)
        scaler = self._make_scaler(torch, amp_enabled)

        def update(loader, sign):
            if loader is None:
                return
            self.model.train()
            for xb, yb in loader:
                xb = xb.to(device, non_blocking=use_cuda)
                yb = yb.to(device, non_blocking=use_cuda)
                xb = self._preprocess_batch(xb, torch, train=True)
                optimizer.zero_grad(set_to_none=True)
                with self._autocast_context(torch, amp_enabled):
                    task_loss = criterion(self.model(xb), yb)
                    prox = sum(
                        (parameter - anchor[name]).pow(2).sum()
                        for name, parameter in self.model.named_parameters()
                        if parameter.requires_grad
                    )
                    loss = float(sign) * task_loss + 0.5 * float(lambda_prox) * prox
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        for _ in range(max(1, int(epochs))):
            update(plus_loader, 1.0)
            update(minus_loader, -float(lambda_minus))
        return self

    def _predict_logits(self, X, batch_size=None):
        torch, nn, F, DataLoader, TensorDataset = self._import_torch()
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")

        X = self._prepare_x(X)
        bs = int(batch_size or self.batch_size)
        device = self.device_
        use_cuda = getattr(device, "type", str(device)) == "cuda"
        ds = TensorDataset(torch.from_numpy(X).float())
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=0, pin_memory=use_cuda)

        logits_all = []
        self.model.eval()
        amp_enabled = bool(self.use_amp and use_cuda)
        with torch.no_grad():
            for (xb,) in loader:
                xb = xb.to(device, non_blocking=use_cuda)
                xb = self._preprocess_batch(xb, torch, train=False)
                with self._autocast_context(torch, amp_enabled):
                    logits = self.model(xb)
                logits_all.append(logits.detach().cpu().numpy())
        return np.vstack(logits_all)

    def predict_proba(self, X):
        logits = self._predict_logits(X)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / (exp.sum(axis=1, keepdims=True) + 1e-12)

    def predict_proba_ensemble(self, X, n_ensemble=5):
        """
        Run n_ensemble forward passes with different random seeds and return
        (ensemble_proba, disagreement_score).

        disagreement_score[i] = fraction of ensemble members whose argmax
        differs from the ensemble's argmax.  0 = perfect agreement, 1 = total
        disagreement across all classes.
        """
        torch, nn, _, _, _ = self._import_torch()
        if self.model is None:
            raise RuntimeError("Model has not been fitted yet.")

        X = self._predict_prep(X)
        device = self.device_
        use_cuda = getattr(device, "type", str(device)) == "cuda"
        amp_enabled = bool(self.use_amp and use_cuda)
        n_classes = self._head_out_features()
        n_samples = X.shape[0]

        all_logits = np.zeros((n_ensemble, n_samples, n_classes), dtype=np.float32)

        for k in range(n_ensemble):
            torch.manual_seed(self.random_state + k)
            np.random.seed(self.random_state + k)
            if use_cuda:
                torch.cuda.manual_seed_all(self.random_state + k)

            X_t = torch.from_numpy(X).float()
            ds = torch.utils.data.TensorDataset(X_t)
            loader = torch.utils.data.DataLoader(
                ds, batch_size=self.batch_size, shuffle=False, num_workers=0
            )

            logits_list = []
            self.model.eval()
            with torch.no_grad():
                for (xb,) in loader:
                    xb = xb.to(device, non_blocking=use_cuda)
                    # First member is the canonical view; later members use
                    # stochastic crop/flip TTA while the network remains in
                    # eval mode.  Merely changing RNG seeds with deterministic
                    # preprocessing produced identical members and zero
                    # disagreement, which made image uncertainty unusable.
                    xb = self._preprocess_batch(xb, torch, train=(k > 0))
                    with self._autocast_context(torch, amp_enabled):
                        logits = self.model(xb)
                    logits_list.append(logits.detach().cpu().numpy())
            logits_k = np.vstack(logits_list)
            all_logits[k] = logits_k

        # Average logits -> ensemble probability
        avg_logits = all_logits.mean(axis=0)
        avg_logits = avg_logits - avg_logits.max(axis=1, keepdims=True)
        ensemble_proba = np.exp(avg_logits)
        ensemble_proba = ensemble_proba / (ensemble_proba.sum(axis=1, keepdims=True) + 1e-12)

        # Disagreement: fraction of members whose argmax != ensemble argmax
        ensemble_argmax = ensemble_proba.argmax(axis=1)
        argmax_per_member = all_logits.argmax(axis=2)  # (n_ensemble, n_samples)
        disagreement = (argmax_per_member != ensemble_argmax).mean(axis=0).astype(np.float32)

        return ensemble_proba, disagreement

    def _predict_prep(self, X):
        # Keep ensemble preprocessing identical to predict_proba, including
        # uint8/0..255 scaling.  The old path clipped uint8 values directly to
        # one, destroying almost all image information during selector scoring.
        return self._prepare_x(X)

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def score(self, X, y):
        return float(accuracy_score(y, self.predict(X)))

    def losses(self, X, y):
        proba = np.asarray(self.predict_proba(X), dtype=float)
        y = np.asarray(y, dtype=int)
        cols = np.clip(y, 0, max(proba.shape[1] - 1, 0))
        p = proba[np.arange(len(y)), cols]
        p = np.clip(np.nan_to_num(p, nan=1e-8, posinf=1.0, neginf=1e-8), 1e-8, 1.0)
        return -np.log(p)


class TorchTabularClassifier:
    """Small MLP for tabular data with direct Eq. (12) fine-tuning support."""

    def __init__(self, random_state=42, epochs=40, batch_size=256, lr=1e-3,
                 hidden_dims=(128, 64), weight_decay=1e-4, device="auto",
                 gradient_drop_schedule=False, gradient_drop_shape=1.0,
                 gradient_drop_start=0.62, gradient_drop_min_step=100,
                 gradient_drop_end_step=200, gradient_drop_end=0.35):
        self.random_state = int(random_state)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.hidden_dims = tuple(int(v) for v in hidden_dims)
        self.weight_decay = float(weight_decay)
        self.device = device
        self.model = None
        self.device_ = None
        self.mean_ = None
        self.scale_ = None
        self.n_classes_ = None
        self.gradient_drop_schedule = bool(gradient_drop_schedule)
        self.gradient_drop_shape = float(gradient_drop_shape)
        self.gradient_drop_start = float(gradient_drop_start)
        self.gradient_drop_min_step = int(gradient_drop_min_step)
        self.gradient_drop_end_step = int(gradient_drop_end_step)
        self.gradient_drop_end = float(gradient_drop_end)
        self.governance_step = 0
        self.gradient_drop_history = []
        self.last_gradient_drop_stats = {}
        # MC-dropout provides the stochastic predictive disagreement signal used by the selector.
        self.mc_dropout_ensemble = os.environ.get(
            "ARGO_TABULAR_MC_DROPOUT", "1",
        ).strip().lower() not in {"0", "false", "no", "off"}

    @staticmethod
    def _import_torch():
        try:
            import torch
            import torch.nn as nn
            from torch.utils.data import DataLoader, TensorDataset
        except Exception as exc:
            raise ImportError("Tabular neural training requires PyTorch.") from exc
        return torch, nn, DataLoader, TensorDataset

    def _resolve_device(self, torch):
        requested = str(self.device or "auto").lower()
        if requested in {"auto", "gpu"}:
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if requested.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for the tabular MLP but is unavailable.")
        return torch.device(requested if requested.startswith("cuda") else "cpu")

    @staticmethod
    def _dense(X):
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X)
        if X.ndim > 2:
            X = X.reshape(len(X), -1)
        return np.nan_to_num(X.astype("float32", copy=False), nan=0.0, posinf=0.0, neginf=0.0)

    def _prepare_x(self, X, fit=False):
        X = self._dense(X)
        if fit:
            self.mean_ = X.mean(axis=0, dtype=np.float64).astype("float32")
            self.scale_ = X.std(axis=0, dtype=np.float64).astype("float32")
            self.scale_[self.scale_ < 1e-6] = 1.0
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Tabular MLP normalizer is not fitted.")
        # Some pandas/sklearn views are read-only; torch.from_numpy warns and
        # has undefined behaviour if such storage is ever mutated.
        return np.ascontiguousarray((X - self.mean_) / self.scale_).copy()

    def _make_model(self, nn, n_features, n_classes):
        layers = []
        width = int(n_features)
        for hidden in self.hidden_dims:
            layers.extend([nn.Linear(width, hidden), nn.ReLU(), nn.LayerNorm(hidden), nn.Dropout(0.15)])
            width = hidden
        layers.append(nn.Linear(width, int(n_classes)))
        return nn.Sequential(*layers)

    @staticmethod
    def _exp_progress(x, shape):
        """Normalized exponential progress: exactly 0 at x=0 and 1 at x=1."""
        x = float(np.clip(x, 0.0, 1.0))
        shape = max(1e-8, float(shape))
        return float(np.expm1(shape * x) / np.expm1(shape))

    def gradient_drop_ratio(self, step=None):
        """Batch-gradient drop schedule with exact 62%/0%/35% anchors."""
        if not self.gradient_drop_schedule:
            return 0.0
        step = int(self.governance_step if step is None else step)
        minimum = max(1, self.gradient_drop_min_step)
        ending = max(minimum + 1, self.gradient_drop_end_step)
        if step <= minimum:
            x = np.clip(step / float(minimum), 0.0, 1.0)
            # Normalized exponential decay: fast early reduction, exactly
            # start at x=0 and zero at x=1.
            k = max(1e-8, self.gradient_drop_shape)
            ratio = self.gradient_drop_start * (
                (np.exp(-k * x) - np.exp(-k)) / (1.0 - np.exp(-k))
            )
        else:
            x = np.clip((step - minimum) / float(ending - minimum), 0.0, 1.0)
            ratio = self.gradient_drop_end * self._exp_progress(
                x, self.gradient_drop_shape
            )
        return float(np.clip(ratio, 0.0, 0.999))

    def set_governance_step(self, step):
        self.governance_step = max(0, int(step))
        return self

    def fit(self, X, y):
        torch, nn, DataLoader, TensorDataset = self._import_torch()
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)
        X = self._prepare_x(X, fit=True)
        y = np.asarray(y, dtype=np.int64)
        self.n_classes_ = int(np.max(y) + 1)
        self.device_ = self._resolve_device(torch)
        self.model = self._make_model(nn, X.shape[1], self.n_classes_).to(self.device_)
        loader = DataLoader(
            TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
            batch_size=min(self.batch_size, max(2, len(y))), shuffle=True, drop_last=False,
        )
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()
        ratio = self.gradient_drop_ratio()
        total_batches = dropped_batches = applied_batches = 0
        for epoch in range(max(1, self.epochs)):
            self.model.train()
            n_batches = len(loader)
            rng = np.random.default_rng(
                self.random_state * 1000003
                + int(self.governance_step) * 1009
                + epoch * 9176
            )
            drop_mask = rng.random(n_batches) < ratio
            # Even at a high drop ratio, every epoch performs at least one
            # optimizer update so the classifier remains trainable.
            if n_batches and np.all(drop_mask):
                drop_mask[int(rng.integers(n_batches))] = False
            for batch_index, (xb, yb) in enumerate(loader):
                total_batches += 1
                if bool(drop_mask[batch_index]):
                    dropped_batches += 1
                    continue
                xb, yb = xb.to(self.device_), yb.to(self.device_)
                optimizer.zero_grad(set_to_none=True)
                criterion(self.model(xb), yb).backward()
                optimizer.step()
                applied_batches += 1
        self.last_gradient_drop_stats = {
            "enabled": bool(self.gradient_drop_schedule),
            "governance_step": int(self.governance_step),
            "scheduled_ratio": float(ratio),
            "total_batches": int(total_batches),
            "dropped_batches": int(dropped_batches),
            "applied_batches": int(applied_batches),
            "realized_ratio": float(dropped_batches / max(1, total_batches)),
        }
        return self

    def fine_tune_delta(self, added_X=None, added_y=None, removed_X=None,
                        removed_y=None, epochs=3, lr_factor=0.1,
                        lambda_minus=1.0, lambda_prox=0.1, batch_size=None):
        if self.model is None:
            raise RuntimeError("Cannot differentially fine-tune an unfitted tabular MLP.")
        torch, nn, DataLoader, TensorDataset = self._import_torch()

        def loader_for(X, y):
            if X is None or y is None or len(y) == 0:
                return None
            values = self._prepare_x(X, fit=False)
            labels = np.asarray(y, dtype=np.int64)
            return DataLoader(
                TensorDataset(torch.from_numpy(values), torch.from_numpy(labels)),
                batch_size=min(int(batch_size or self.batch_size), max(2, len(labels))),
                shuffle=True, drop_last=False,
            )

        plus_loader = loader_for(added_X, added_y)
        minus_loader = loader_for(removed_X, removed_y)
        if plus_loader is None and minus_loader is None:
            return self
        anchor = {name: p.detach().clone() for name, p in self.model.named_parameters() if p.requires_grad}
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr * float(lr_factor), weight_decay=0.0)
        criterion = nn.CrossEntropyLoss()

        def update(loader, sign):
            if loader is None:
                return
            self.model.train()
            for xb, yb in loader:
                xb, yb = xb.to(self.device_), yb.to(self.device_)
                optimizer.zero_grad(set_to_none=True)
                task = criterion(self.model(xb), yb)
                prox = sum((p - anchor[name]).pow(2).sum() for name, p in self.model.named_parameters() if p.requires_grad)
                (float(sign) * task + 0.5 * float(lambda_prox) * prox).backward()
                optimizer.step()

        for _ in range(max(1, int(epochs))):
            update(plus_loader, +1.0)
            update(minus_loader, -float(lambda_minus))
        return self

    def predict_proba(self, X):
        torch, _, DataLoader, TensorDataset = self._import_torch()
        values = self._prepare_x(X, fit=False)
        loader = DataLoader(TensorDataset(torch.from_numpy(values)), batch_size=self.batch_size, shuffle=False)
        output = []
        self.model.eval()
        with torch.no_grad():
            for (xb,) in loader:
                output.append(torch.softmax(self.model(xb.to(self.device_)), dim=1).cpu().numpy())
        return np.vstack(output) if output else np.empty((0, self.n_classes_), dtype="float32")

    def predict(self, X):
        return self.predict_proba(X).argmax(axis=1)

    def score(self, X, y):
        return float(accuracy_score(y, self.predict(X)))

    def losses(self, X, y):
        proba = np.clip(self.predict_proba(X), 1e-8, 1.0)
        y = np.asarray(y, dtype=int)
        return -np.log(proba[np.arange(len(y)), y])

    def predict_proba_ensemble(self, X, n_ensemble=5):
        """MC-dropout ensemble: the tabular analogue of the image TTA ensemble.

        Returns (ensemble_proba, disagreement) where disagreement[i] is the
        fraction of members whose argmax differs from the ensemble argmax,
        matching TorchCIFARClassifier.predict_proba_ensemble.  The MLP contains
        nn.Dropout, so putting only the dropout modules into train mode across
        n_ensemble stochastic forward passes yields genuinely different members;
        LayerNorm and every other module stay in eval mode.

        The previous implementation returned a hard-coded zero vector, which
        capped the relabel/repair heuristic at 0.35 + 0.30 = 0.65 and made
        selection_threshold = 0.70 unreachable, so neither selector ever fired
        on tabular data.
        """
        torch, nn, DataLoader, TensorDataset = self._import_torch()
        # The generator snapshot MUST be the first thing this method does.
        # `predict_proba` and the `DataLoader` constructor below each draw from
        # the global RNG (measured: the post-call stream was offset by exactly
        # two draws when the snapshot was taken later), and torch.manual_seed()
        # inside the member loop mutates the global generator outright.
        # Selectors call this method repeatedly during training, so without a
        # full-body save/restore the uncertainty signal would silently rewire
        # the RNG stream that later weight draws and dropout depend on and
        # change the downstream fit.
        cpu_state = torch.get_rng_state()
        cuda_states = (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available() else None
        )
        try:
            base = self.predict_proba(X)
            empty = np.zeros(len(base), dtype="float32")
            n_members = max(1, int(n_ensemble))
            if not getattr(self, "mc_dropout_ensemble", True) or n_members < 2:
                return base, empty
            if self.model is None:
                return base, empty
            dropouts = [
                m for m in self.model.modules() if isinstance(m, nn.Dropout)
            ]
            if not dropouts:
                return base, empty

            values = self._prepare_x(X, fit=False)
            loader = DataLoader(
                TensorDataset(torch.from_numpy(values)),
                batch_size=self.batch_size, shuffle=False,
            )
            member_probas = np.zeros(
                (n_members, len(base), int(self.n_classes_)), dtype="float32",
            )
            self.model.eval()
            for module in dropouts:
                module.train()
            for k in range(n_members):
                # Seeded per member so repeated calls are reproducible.
                torch.manual_seed(self.random_state + k)
                if cuda_states is not None:
                    torch.cuda.manual_seed_all(self.random_state + k)
                chunks = []
                with torch.no_grad():
                    for (xb,) in loader:
                        xb = xb.to(self.device_)
                        chunks.append(
                            torch.softmax(self.model(xb), dim=1).cpu().numpy()
                        )
                member_probas[k] = np.vstack(chunks) if chunks else base

            ensemble_proba = member_probas.mean(axis=0).astype("float32")
            ensemble_argmax = ensemble_proba.argmax(axis=1)
            member_argmax = member_probas.argmax(axis=2)
            disagreement = (
                (member_argmax != ensemble_argmax).mean(axis=0).astype("float32")
            )
            return ensemble_proba, disagreement
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_states is not None:
                torch.cuda.set_rng_state_all(cuda_states)
            self.model.eval()


class DownstreamModel:
    """
    Dataset-aware downstream classifier.

    model_type:
      - tabular_neural: PyTorch MLP (canonical tabular downstream)
      - text: sklearn SGD logistic classifier (canonical text downstream)
      - image: GPU-aware PyTorch ResNet classifier (canonical image downstream)
      - auto: choose by feature shape
    """

    def __init__(
        self,
        random_state=42,
        model_type="auto",
        device="auto",
        image_epochs=30,
        image_batch_size=128,
        image_num_workers=0,
        image_lr=0.003,
        image_backbone="resnet50_pretrained",
        image_resnet_layers=(2, 2, 2, 2),
        image_width_multiplier=1.0,
        tabular_epochs=40,
        tabular_batch_size=256,
        tabular_lr=1e-3,
        tabular_hidden_dims=(128, 64),
        tabular_gradient_drop_schedule=False,
        tabular_gradient_drop_shape=1.0,
        tabular_gradient_drop_start=0.62,
        tabular_gradient_drop_min_step=100,
        tabular_gradient_drop_end_step=200,
        tabular_gradient_drop_end=0.35,
    ):
        self.random_state = random_state
        # Legacy aliases collapse onto the canonical tabular MLP family.
        if str(model_type or "").lower() in {"tabular", "adult", "synthetic",
                                             "tabular_svm", "linear_svm", "svm"}:
            model_type = "tabular_neural"
        self.model_type = model_type
        self.device = device
        self.image_epochs = image_epochs
        self.image_batch_size = image_batch_size
        self.image_num_workers = image_num_workers
        self.image_lr = image_lr
        self.image_backbone = image_backbone
        self.image_resnet_layers = tuple(int(x) for x in image_resnet_layers)
        self.image_width_multiplier = float(image_width_multiplier)
        self.tabular_epochs = int(tabular_epochs)
        self.tabular_batch_size = int(tabular_batch_size)
        self.tabular_lr = float(tabular_lr)
        self.tabular_hidden_dims = tuple(int(v) for v in tabular_hidden_dims)
        self.tabular_gradient_drop_schedule = bool(tabular_gradient_drop_schedule)
        self.tabular_gradient_drop_shape = float(tabular_gradient_drop_shape)
        self.tabular_gradient_drop_start = float(tabular_gradient_drop_start)
        self.tabular_gradient_drop_min_step = int(tabular_gradient_drop_min_step)
        self.tabular_gradient_drop_end_step = int(tabular_gradient_drop_end_step)
        self.tabular_gradient_drop_end = float(tabular_gradient_drop_end)
        self.governance_step = 0
        self.gradient_drop_history = []
        self.model = None
        self._text_ensemble = None

    def _make_image_model(self):
        return TorchCIFARClassifier(
            random_state=self.random_state,
            device=self.device,
            epochs=self.image_epochs,
            batch_size=self.image_batch_size,
            num_workers=self.image_num_workers,
            lr=self.image_lr,
            backbone=self.image_backbone,
            resnet_layers=self.image_resnet_layers,
            width_multiplier=self.image_width_multiplier,
        )

    def _make_tabular_neural_model(self):
        return TorchTabularClassifier(
            random_state=self.random_state,
            device=self.device,
            epochs=self.tabular_epochs,
            batch_size=self.tabular_batch_size,
            lr=self.tabular_lr,
            hidden_dims=self.tabular_hidden_dims,
            gradient_drop_schedule=self.tabular_gradient_drop_schedule,
            gradient_drop_shape=self.tabular_gradient_drop_shape,
            gradient_drop_start=self.tabular_gradient_drop_start,
            gradient_drop_min_step=self.tabular_gradient_drop_min_step,
            gradient_drop_end_step=self.tabular_gradient_drop_end_step,
            gradient_drop_end=self.tabular_gradient_drop_end,
        )

    def set_governance_step(self, step):
        self.governance_step = max(0, int(step))
        current = self.model
        if hasattr(current, "set_governance_step"):
            current.set_governance_step(self.governance_step)
        return self

    def _make_text_model(self):
        # Canonical text protocol downstream, identical to make_classifier() in
        # run_text_controlled.py and train_text_reference_checkpoints.py:
        # averaged (ASGD), class-balanced L2 logistic regression.  The previous
        # alpha=1e-4 / max_iter=300 / tol=1e-3 configuration underfit imbalanced
        # text data (TREC) and never converged within the iteration cap.
        return SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-5,
            max_iter=30,
            tol=1e-4,
            class_weight="balanced",
            average=True,
            random_state=self.random_state,
        )

    def _make_model(self, X):
        n_features = X.shape[1] if len(X.shape) > 1 else 1
        mt = (self.model_type or "auto").lower()

        if mt in {"image", "cifar", "cifar10"}:
            return self._make_image_model()

        if mt in {"text", "linear"}:
            return self._make_text_model()

        if mt in {"tabular_neural", "tabular_mlp", "mlp"}:
            return self._make_tabular_neural_model()

        if len(X.shape) == 4 and X.shape[1] == 3:
            return self._make_image_model()

        if n_features > 300:
            return SGDClassifier(loss="log_loss", max_iter=300, tol=1e-3, alpha=1e-4, random_state=self.random_state)

        return self._make_tabular_neural_model()

    def fit(self, X, y):
        self.model = self._make_model(X)
        if hasattr(self.model, "set_governance_step"):
            self.model.set_governance_step(self.governance_step)
        self.model.fit(X, y)
        stats = getattr(self.model, "last_gradient_drop_stats", None)
        if stats:
            self.gradient_drop_history.append(dict(stats))
        self._fit_text_ensemble(X, y)
        return self

    _text_ensemble_size = 5

    def _fit_text_ensemble(self, X, y):
        """Bagged logistic ensemble backing the relabel disagreement term d_i.

        Section 4.1.3 scores relabel candidates with
        0.35*mismatch + 0.30*loss + 0.35*disagreement.  For text the downstream
        model is a single SGDClassifier, so the generic fallback used to return
        zero disagreement and the whole d_i term collapsed.  Bootstrap-bagged
        replicas of the fitted classifier provide a real disagreement signal.
        """
        self._text_ensemble = None
        mt = str(self.model_type or "auto").lower()
        if mt not in {"text", "linear"} or not isinstance(self.model, SGDClassifier):
            return
        y = np.asarray(y)
        n = len(y)
        if n < 50:
            return
        seed = int(self.random_state if self.random_state is not None else 42)
        rng = np.random.default_rng(seed)
        # Fixed bootstrap draws keep the ensemble deterministic regardless of
        # whether members are fitted serially or in parallel.
        boot_idx = [rng.integers(0, n, n) for _ in range(self._text_ensemble_size)]
        base = self.model

        def _fit_member(b, idx):
            from sklearn.base import clone

            if len(np.unique(y[idx])) < 2:
                return None
            est = clone(base)
            est.set_params(random_state=seed + 1000 * (b + 1))
            est.fit(X[idx], y[idx])
            return est

        try:
            from joblib import Parallel, delayed

            fitted = Parallel(n_jobs=self._text_ensemble_size, backend="loky")(
                delayed(_fit_member)(b, idx) for b, idx in enumerate(boot_idx)
            )
        except Exception:
            fitted = [_fit_member(b, idx) for b, idx in enumerate(boot_idx)]
        members = [m for m in fitted if m is not None]
        self._text_ensemble = members or None

    def predict(self, X):
        return self.model.predict(X)

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def score(self, X, y):
        return self.model.score(X, y)

    def losses(self, X, y):
        if hasattr(self.model, "losses"):
            return self.model.losses(X, y)
        proba = self.predict_proba(X)
        y = np.asarray(y, dtype=int)
        clipped = np.clip(proba, 1e-8, 1.0)
        return -np.log(clipped[np.arange(len(y)), y])

    def predict_proba_ensemble(self, X, n_ensemble=5):
        if hasattr(self.model, "predict_proba_ensemble"):
            return self.model.predict_proba_ensemble(X, n_ensemble=n_ensemble)
        members = getattr(self, "_text_ensemble", None)
        if members:
            members = members[: max(2, int(n_ensemble))]
            reference_classes = np.asarray(self.model.classes_)
            probas = []
            for m in members:
                p = np.asarray(m.predict_proba(X), dtype=float)
                m_classes = np.asarray(m.classes_)
                if m_classes.shape != reference_classes.shape or np.any(m_classes != reference_classes):
                    aligned = np.zeros((p.shape[0], len(reference_classes)), dtype=float)
                    positions = {c: i for i, c in enumerate(reference_classes)}
                    for j, c in enumerate(m_classes):
                        if c in positions:
                            aligned[:, positions[c]] = p[:, j]
                    p = aligned
                probas.append(p)
            stack = np.stack(probas, axis=0)
            mean_proba = stack.mean(axis=0)
            # Mean total-variation distance of each member to the ensemble mean.
            disagreement = np.abs(stack - mean_proba).sum(axis=2).mean(axis=0) * 0.5
            return mean_proba, np.clip(disagreement, 0.0, 1.0)
        # Fallback for non-Torch models: just return single-model proba + zero disagreement
        proba = self.predict_proba(X)
        return proba, np.zeros(len(X))

    def save(self, path, metadata=None):
        """Persist the fitted downstream model and its construction settings."""
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted downstream model.")
        import joblib

        payload = {
            "model": self.model,
            "settings": {
                "random_state": self.random_state,
                "model_type": self.model_type,
                "image_epochs": self.image_epochs,
                "image_batch_size": self.image_batch_size,
                "image_lr": self.image_lr,
                "image_backbone": self.image_backbone,
                "image_resnet_layers": list(self.image_resnet_layers),
                "image_width_multiplier": self.image_width_multiplier,
                "tabular_epochs": self.tabular_epochs,
                "tabular_batch_size": self.tabular_batch_size,
                "tabular_lr": self.tabular_lr,
                "tabular_hidden_dims": self.tabular_hidden_dims,
                "tabular_gradient_drop_schedule": self.tabular_gradient_drop_schedule,
                "tabular_gradient_drop_shape": self.tabular_gradient_drop_shape,
                "tabular_gradient_drop_start": self.tabular_gradient_drop_start,
                "tabular_gradient_drop_min_step": self.tabular_gradient_drop_min_step,
                "tabular_gradient_drop_end_step": self.tabular_gradient_drop_end_step,
                "tabular_gradient_drop_end": self.tabular_gradient_drop_end,
            },
            "metadata": dict(metadata or {}),
        }
        try:
            joblib.dump(payload, path)
            return path
        except Exception as exc:
            net = getattr(self.model, "model", None)
            if net is None or not hasattr(net, "state_dict"):
                raise
            import json
            from pathlib import Path
            import torch
            path = Path(path)
            torch_path = path.with_suffix(".pt")
            torch.save(
                {
                    "format": "argo_torch_state_dict_v1",
                    "pickle_error": str(exc),
                    "settings": payload["settings"],
                    "n_classes": getattr(self.model, "n_classes_", None),
                    "backbone": getattr(self.model, "backbone", None),
                    "state_dict": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                    "metadata": payload["metadata"],
                },
                torch_path,
            )
            path.write_text(
                json.dumps(
                    {"torch_checkpoint": str(torch_path), "pickle_error": str(exc)},
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[save] joblib pickle failed ({exc}); wrote {torch_path}", flush=True)
            return path

    @classmethod
    def load(cls, path):
        """Load a checkpoint written by :meth:`save`."""
        import joblib

        payload = joblib.load(path)
        settings = dict(payload.get("settings", {}))
        instance = cls(**settings)
        instance.model = payload["model"]
        return instance, dict(payload.get("metadata", {}))



# -----------------------------------------------------------------------------
# DifferentialDownstreamModel
#
# Dirty-region replay for tabular/text downstream classifiers.
# Stage 1 freezes high-confidence clean rows, trains an incremental SGD
# classifier on those rows once, then each cleaning step rebuilds from that
# clean snapshot and replays only the active dirty region.
# -----------------------------------------------------------------------------

class DifferentialDownstreamModel:
    """
    Local proximal implementation of the paper's differential objective
    (Eq. 12).  ResNet and tabular MLP update the current torch parameters;
    text updates the current logistic parameters.  Periodic checkpoints fully
    retrain the same downstream family on the current dataset.
    """

    def __init__(
        self,
        base_model,
        clean_indices=None,
        use_differential=True,
        clean_epochs=5,
        dirty_epochs=1,
        dirty_scope="active",
        alpha=1e-4,
        random_state=None,
        verbose=False,
        image_ft_epochs=3,
        image_ft_lr_factor=0.05,
        image_ft_batch_size=None,
        delta_lr=0.05,
        lambda_minus=1.0,
        lambda_prox=0.1,
        delta_steps=3,
        max_delta_samples=4096,
    ):
        self._base = base_model
        self._use_differential = bool(use_differential)
        self._verbose = bool(verbose)
        self._clean_epochs = max(1, int(clean_epochs))
        self._dirty_epochs = max(1, int(dirty_epochs))
        self._dirty_scope = str(dirty_scope or "active").lower()
        if self._dirty_scope not in {"active", "current"}:
            raise ValueError("dirty_scope must be 'active' or 'current'")
        self._alpha = float(alpha)
        self._random_state = (
            int(random_state)
            if random_state is not None
            else int(getattr(base_model, "random_state", 42))
        )
        self.model_type = getattr(base_model, "model_type", "auto")
        self._clean_indices = (
            set(int(i) for i in clean_indices)
            if clean_indices is not None
            else set()
        )
        self._classes = None
        self._clean_mask = None
        self._clean_snapshot = None
        self._model = None
        self._is_fitted = False
        self._last_dirty_indices = np.array([], dtype=int)
        self._last_active_dirty_count = 0
        self._delta_lr = float(delta_lr)
        self._lambda_minus = float(lambda_minus)
        self._lambda_prox = float(lambda_prox)
        self._delta_steps = max(1, int(delta_steps))
        self._max_delta_samples = max(1, int(max_delta_samples))
        self._image_ft_epochs = max(1, int(image_ft_epochs))
        self._image_ft_lr_factor = float(image_ft_lr_factor)
        self._image_ft_batch_size = image_ft_batch_size
        self._image_classifier = None
        self._tabular_classifier = None

    def _is_image_model(self):
        mt = str(self.model_type or "auto").lower()
        return mt in {"image", "cifar", "cifar10"}

    def _is_tabular_neural_model(self):
        return str(self.model_type or "").lower() in {"tabular_neural", "tabular_mlp", "mlp"}

    def _is_incremental_supported(self):
        mt = str(self.model_type or "auto").lower()
        return mt in {"auto", "text", "linear"}

    def _new_incremental_estimator(self):
        return SGDClassifier(
            loss="log_loss",
            alpha=self._alpha,
            max_iter=1,
            tol=None,
            random_state=self._random_state,
        )

    @staticmethod
    def _safe_rows(X, idx):
        return X[idx]

    @staticmethod
    def _normalise_clean_mask(n, clean_indices=None, clean_mask=None):
        if clean_mask is not None:
            mask = np.asarray(clean_mask, dtype=bool).copy()
            if len(mask) != n:
                raise ValueError(
                    f"clean_mask length {len(mask)} does not match training size {n}"
                )
            return mask
        mask = np.zeros(n, dtype=bool)
        if clean_indices is not None:
            idx = np.asarray(list(clean_indices), dtype=int)
            idx = idx[(idx >= 0) & (idx < n)]
            mask[idx] = True
        return mask

    def _partial_fit_epochs(self, estimator, X_part, y_part, epochs, classes=None):
        if len(y_part) == 0:
            return estimator
        first = not hasattr(estimator, "classes_")
        for _ in range(max(1, int(epochs))):
            if first:
                estimator.partial_fit(X_part, y_part, classes=classes)
                first = False
            else:
                estimator.partial_fit(X_part, y_part)
        return estimator

    def _fallback_full_fit(self, X, y):
        if self._verbose:
            print("[DiffModel] fallback full fit for unsupported model type")
        self._base.fit(X, y)
        self._model = self._base.model
        self._is_fitted = True
        return self

    def pretrain_clean(self, X, y, clean_indices=None, clean_mask=None):
        y = np.asarray(y)
        n = len(y)
        if self._is_image_model():
            current = getattr(self._base, "model", None)
            if not isinstance(current, TorchCIFARClassifier) or current.model is None:
                return self._fallback_full_fit(X, y)
            # Start from theta_t: a copy of the currently fitted ResNet.  The
            # local update must not rebuild or reinitialize the image network.
            self._image_classifier = deepcopy(current)
            self._model = self._image_classifier.model
            self._is_fitted = True
            self._classes = np.arange(int(np.max(y)) + 1, dtype=int)
            return self
        if self._is_tabular_neural_model():
            current = getattr(self._base, "model", None)
            if not isinstance(current, TorchTabularClassifier) or current.model is None:
                return self._fallback_full_fit(X, y)
            self._tabular_classifier = deepcopy(current)
            self._model = self._tabular_classifier.model
            self._is_fitted = True
            self._classes = np.arange(int(np.max(y)) + 1, dtype=int)
            return self
        if not self._use_differential or not self._is_incremental_supported():
            return self._fallback_full_fit(X, y)
        # Eq. (12) starts from theta_t, the current downstream model.  Stage-I
        # high-confidence rows initialize selectors; they are not a permanently
        # frozen downstream-training subset.  Fit the surrogate on the complete
        # current training set before applying local deltas.
        self._clean_mask = np.zeros(n, dtype=bool)
        self._classes = np.arange(int(np.max(y)) + 1, dtype=int)
        train_idx = np.arange(n, dtype=int)
        X_clean = self._safe_rows(X, train_idx)
        y_clean = y[train_idx]
        current = getattr(self._base, "model", None)
        if (
            str(self.model_type or "").lower() in {"text", "linear"}
            and isinstance(current, SGDClassifier)
            and hasattr(current, "coef_")
        ):
            # Text differential training updates the current logistic model
            # directly, rather than initializing an unrelated surrogate.
            est = deepcopy(current)
        else:
            est = self._new_incremental_estimator()
            self._partial_fit_epochs(
                est,
                X_clean,
                y_clean,
                epochs=self._clean_epochs,
                classes=self._classes,
            )
        self._clean_snapshot = deepcopy(est)
        self._model = deepcopy(est)
        self._is_fitted = True
        self._last_dirty_indices = np.array([], dtype=int)
        self._last_active_dirty_count = 0
        if self._verbose:
            print(
                f"[DiffModel] surrogate pretrain | rows={n} epochs={self._clean_epochs}"
            )
        return self

    def _bounded_delta(self, X, y):
        if X is None or y is None:
            return None, None
        y = np.asarray(y, dtype=int)
        if len(y) == 0:
            return None, None
        from scipy.sparse import issparse
        if issparse(X):
            X = X.tocsr()
            if len(y) > self._max_delta_samples:
                rng = np.random.default_rng(self._random_state)
                keep = rng.choice(len(y), size=self._max_delta_samples, replace=False)
                X, y = X[keep], y[keep]
            return X, y
        X = np.asarray(X)
        if len(y) > self._max_delta_samples:
            rng = np.random.default_rng(self._random_state)
            keep = rng.choice(len(y), size=self._max_delta_samples, replace=False)
            X, y = X[keep], y[keep]
        if X.ndim > 2:
            X = X.reshape(len(X), -1)
        return np.nan_to_num(X.astype("float64", copy=False)), y

    @staticmethod
    def _logistic_gradient(estimator, X, y):
        """Gradient of sklearn SGDClassifier's binary/OvR log loss."""
        if X is None or y is None or len(y) == 0:
            return np.zeros_like(estimator.coef_), np.zeros_like(estimator.intercept_)
        logits = X @ estimator.coef_.T + estimator.intercept_
        logits = np.clip(logits, -30.0, 30.0)
        if estimator.coef_.shape[0] == 1:
            probabilities = 1.0 / (1.0 + np.exp(-logits))
            target = (y == estimator.classes_[-1]).astype(float)[:, None]
        else:
            # sklearn's multiclass log-loss path is multinomial; use the
            # corresponding softmax gradient rather than independent sigmoids.
            shifted = logits - logits.max(axis=1, keepdims=True)
            probabilities = np.exp(shifted)
            probabilities /= probabilities.sum(axis=1, keepdims=True) + 1e-12
            target = (y[:, None] == estimator.classes_[None, :]).astype(float)
        error = probabilities - target
        return error.T @ X / len(y), error.mean(axis=0)

    def fit_delta(
        self,
        old_X,
        old_y,
        added_X=None,
        added_y=None,
        removed_X=None,
        removed_y=None,
        action_name=None,
    ):
        """Apply Eq. (12) to the local surrogate for one governance step."""
        if self._is_image_model():
            if self._image_classifier is None:
                self.pretrain_clean(old_X, old_y)
            added_X, added_y = self._bounded_delta_preserve_shape(added_X, added_y)
            removed_X, removed_y = self._bounded_delta_preserve_shape(removed_X, removed_y)
            self._image_classifier.fine_tune_delta(
                added_X=added_X,
                added_y=added_y,
                removed_X=removed_X,
                removed_y=removed_y,
                epochs=self._image_ft_epochs,
                lr_factor=self._image_ft_lr_factor,
                lambda_minus=self._lambda_minus,
                lambda_prox=self._lambda_prox,
                batch_size=self._image_ft_batch_size,
            )
            self._model = self._image_classifier.model
            self._is_fitted = True
            self._last_active_dirty_count = int(
                (0 if added_y is None else len(added_y))
                + (0 if removed_y is None else len(removed_y))
            )
            return self
        if self._is_tabular_neural_model():
            if self._tabular_classifier is None:
                self.pretrain_clean(old_X, old_y)
            added_X, added_y = self._bounded_delta_preserve_shape(added_X, added_y)
            removed_X, removed_y = self._bounded_delta_preserve_shape(removed_X, removed_y)
            self._tabular_classifier.fine_tune_delta(
                added_X=added_X, added_y=added_y,
                removed_X=removed_X, removed_y=removed_y,
                epochs=self._image_ft_epochs,
                lr_factor=self._image_ft_lr_factor,
                lambda_minus=self._lambda_minus,
                lambda_prox=self._lambda_prox,
                batch_size=self._image_ft_batch_size,
            )
            self._model = self._tabular_classifier.model
            self._is_fitted = True
            self._last_active_dirty_count = int(
                (0 if added_y is None else len(added_y))
                + (0 if removed_y is None else len(removed_y))
            )
            return self
        if self._clean_snapshot is None:
            self.pretrain_clean(old_X, old_y)
        estimator = deepcopy(self._model)
        added_X, added_y = self._bounded_delta(added_X, added_y)
        removed_X, removed_y = self._bounded_delta(removed_X, removed_y)
        theta_coef = estimator.coef_.copy()
        theta_intercept = estimator.intercept_.copy()
        for _ in range(self._delta_steps):
            plus_w, plus_b = self._logistic_gradient(estimator, added_X, added_y)
            minus_w, minus_b = self._logistic_gradient(estimator, removed_X, removed_y)
            grad_w = (
                plus_w - self._lambda_minus * minus_w
                + self._lambda_prox * (estimator.coef_ - theta_coef)
            )
            grad_b = (
                plus_b - self._lambda_minus * minus_b
                + self._lambda_prox * (estimator.intercept_ - theta_intercept)
            )
            estimator.coef_ -= self._delta_lr * grad_w
            estimator.intercept_ -= self._delta_lr * grad_b
        self._model = estimator
        self._clean_snapshot = deepcopy(estimator)
        self._is_fitted = True
        self._last_active_dirty_count = int(
            (0 if added_y is None else len(added_y))
            + (0 if removed_y is None else len(removed_y))
        )
        if self._verbose:
            print(
                f"[DiffModel] Eq.12 update | action={action_name} "
                f"added={0 if added_y is None else len(added_y)} "
                f"removed={0 if removed_y is None else len(removed_y)}"
            )
        return self

    def _bounded_delta_preserve_shape(self, X, y):
        if X is None or y is None:
            return None, None
        y = np.asarray(y, dtype=int)
        if len(y) == 0:
            return None, None
        X = np.asarray(X)
        if len(y) > self._max_delta_samples:
            rng = np.random.default_rng(self._random_state)
            keep = rng.choice(len(y), size=self._max_delta_samples, replace=False)
            X, y = X[keep], y[keep]
        return X, y

    def fit(self, X, y, dirty_indices=None, clean_mask=None, action_name=None, **kwargs):
        y = np.asarray(y)
        n = len(y)
        if (
            self._is_image_model()
            or self._is_tabular_neural_model()
        ):
            # These families keep their own theta_t and update it locally.
            if self._is_image_model():
                if self._image_classifier is None:
                    self.pretrain_clean(X, y)
            elif self._is_tabular_neural_model():
                if self._tabular_classifier is None:
                    self.pretrain_clean(X, y)
            return self
        if not self._use_differential or not self._is_incremental_supported():
            return self._fallback_full_fit(X, y)
        if self._clean_snapshot is None:
            self.pretrain_clean(X, y, clean_mask=clean_mask)
        if clean_mask is not None:
            self._clean_mask = self._normalise_clean_mask(n, clean_mask=clean_mask)
        elif self._clean_mask is None or len(self._clean_mask) != n:
            self._clean_mask = np.zeros(n, dtype=bool)
        current_dirty = (
            np.asarray(dirty_indices, dtype=int)
            if dirty_indices is not None
            else np.array([], dtype=int)
        )
        current_dirty = current_dirty[(current_dirty >= 0) & (current_dirty < n)]
        if self._dirty_scope == "active":
            dirty_idx = np.where(~self._clean_mask)[0]
        else:
            dirty_idx = current_dirty
        est = deepcopy(self._clean_snapshot)
        if len(dirty_idx) > 0:
            self._partial_fit_epochs(
                est,
                self._safe_rows(X, dirty_idx),
                y[dirty_idx],
                epochs=self._dirty_epochs,
            )
        self._model = est
        self._is_fitted = True
        self._last_dirty_indices = current_dirty
        self._last_active_dirty_count = int(len(dirty_idx))
        if self._verbose:
            print(
                f"[DiffModel] dirty replay | scope={self._dirty_scope} "
                f"current={len(current_dirty)} active={len(dirty_idx)} "
                f"epochs={self._dirty_epochs} action={action_name}"
            )
        return self

    def predict(self, X):
        if self._image_classifier is not None:
            return self._image_classifier.predict(X)
        if self._tabular_classifier is not None:
            return self._tabular_classifier.predict(X)
        return self._model.predict(X)

    def predict_proba(self, X):
        if self._image_classifier is not None:
            return self._image_classifier.predict_proba(X)
        if self._tabular_classifier is not None:
            return self._tabular_classifier.predict_proba(X)
        if hasattr(self._model, "predict_proba"):
            return self._model.predict_proba(X)
        pred = self._model.predict(X)
        n_classes = len(self._classes) if self._classes is not None else int(np.max(pred) + 1)
        proba = np.zeros((len(pred), n_classes), dtype=float)
        proba[np.arange(len(pred)), pred.astype(int)] = 1.0
        return proba

    def score(self, X, y):
        if self._image_classifier is not None:
            return self._image_classifier.score(X, y)
        if self._tabular_classifier is not None:
            return self._tabular_classifier.score(X, y)
        return self._model.score(X, y)

    def losses(self, X, y):
        proba = self.predict_proba(X)
        y = np.asarray(y, dtype=int)
        clipped = np.clip(proba, 1e-8, 1.0)
        return -np.log(clipped[np.arange(len(y)), y])

    def predict_proba_ensemble(self, X, n_ensemble=5):
        if self._image_classifier is not None:
            return self._image_classifier.predict_proba_ensemble(X, n_ensemble=n_ensemble)
        if self._tabular_classifier is not None:
            return self._tabular_classifier.predict_proba_ensemble(X, n_ensemble=n_ensemble)
        # Text path: reuse the bagged ensemble from the last exact full fit of
        # the base downstream model so relabel disagreement stays informative
        # between periodic retraining checkpoints.
        if getattr(self._base, "_text_ensemble", None):
            return self._base.predict_proba_ensemble(X, n_ensemble=n_ensemble)
        proba = self.predict_proba(X)
        return proba, np.zeros(len(X))

    @property
    def model(self):
        return self._model

    @property
    def is_differential_enabled(self):
        return self._use_differential

    @property
    def clean_indices(self):
        return self._clean_indices

    @property
    def last_active_dirty_count(self):
        return self._last_active_dirty_count
