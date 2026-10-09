#!/usr/bin/env python3
"""
Entrenamiento de ResNet en CIFAR-10 para probar un servidor con GPU NVIDIA (CUDA).
Si no se detecta una GPU NVIDIA usable, el script se detiene con un error.

Uso:
  # 1 GPU (la 0 por defecto; --gpu para elegir otra)
  python train_resnet.py --epochs 10
  python train_resnet.py --gpu 1 --epochs 10

  # Varias GPUs en un nodo (DDP + NCCL)
  torchrun --nproc_per_node=4 train_resnet.py --epochs 10

  # Sin internet: datos sintéticos (mide solo rendimiento)
  python train_resnet.py --fake-data --epochs 2

Requisitos:
  - Driver NVIDIA instalado (comprobar con: nvidia-smi)
  - PyTorch con soporte CUDA, p. ej.:
      pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
"""
import argparse
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def parse_args():
    p = argparse.ArgumentParser(description="ResNet en CIFAR-10 (test de servidor)")
    p.add_argument("--arch", default="resnet18",
                   choices=["resnet18", "resnet34", "resnet50", "resnet101"])
    p.add_argument("--gpu", type=int, default=0,
                   help="índice de la GPU NVIDIA a usar (solo sin torchrun)")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=256, help="por GPU")
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--fake-data", action="store_true",
                   help="usar datos aleatorios (sin descarga)")
    p.add_argument("--no-amp", action="store_true", help="desactivar precisión mixta")
    p.add_argument("--compile", action="store_true", help="usar torch.compile")
    p.add_argument("--save", default="resnet_cifar10.pt")
    return p.parse_args()


def require_nvidia_gpu():
    """Comprueba que hay una GPU NVIDIA usable por PyTorch; si no, aborta."""
    if torch.version.cuda is None:
        raise SystemExit(
            "ERROR: este PyTorch no tiene soporte CUDA (es una build solo CPU).\n"
            "Instala la versión CUDA, p. ej.:\n"
            "  pip install torch torchvision --index-url "
            "https://download.pytorch.org/whl/cu124")
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        raise SystemExit(
            "ERROR: no se detecta ninguna GPU NVIDIA.\n"
            "Comprueba el driver con 'nvidia-smi' y la variable CUDA_VISIBLE_DEVICES.")


def setup_distributed():
    """Inicializa DDP con NCCL si se lanza con torchrun."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        dist.init_process_group("nccl")
        return True, dist.get_rank(), dist.get_world_size(), local_rank
    return False, 0, 1, None


def get_device(gpu_index):
    n = torch.cuda.device_count()
    if gpu_index >= n:
        raise SystemExit(f"ERROR: se pidió la GPU {gpu_index}, pero solo hay {n} "
                         f"(índices 0..{n - 1}).")
    torch.cuda.set_device(gpu_index)
    return torch.device(f"cuda:{gpu_index}")


def build_model(arch, num_classes=10):
    model = getattr(torchvision.models, arch)(weights=None, num_classes=num_classes)
    # Adaptar la ResNet a imágenes de 32x32
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def build_datasets(args, is_main, distributed):
    if args.fake_data:
        tf = T.Compose([T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])
        train = torchvision.datasets.FakeData(50000, (3, 32, 32), 10, transform=tf)
        test = torchvision.datasets.FakeData(10000, (3, 32, 32), 10, transform=tf)
        return train, test

    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])

    # Solo el proceso principal descarga; el resto espera
    if is_main:
        torchvision.datasets.CIFAR10(args.data_dir, train=True, download=True)
        torchvision.datasets.CIFAR10(args.data_dir, train=False, download=True)
    if distributed:
        dist.barrier()

    train = torchvision.datasets.CIFAR10(args.data_dir, train=True, transform=train_tf)
    test = torchvision.datasets.CIFAR10(args.data_dir, train=False, transform=test_tf)
    return train, test


def reduce_sum(t, distributed):
    if distributed:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler,
                    device, use_amp, distributed):
    model.train()
    stats = torch.zeros(3, device=device)  # loss_sum, correct, total
    start = time.time()
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=use_amp):
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        stats[0] += loss.detach() * x.size(0)
        stats[1] += (out.argmax(1) == y).sum()
        stats[2] += x.size(0)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.time() - start
    stats = reduce_sum(stats, distributed)
    loss = (stats[0] / stats[2]).item()
    acc = (stats[1] / stats[2]).item() * 100
    throughput = stats[2].item() / elapsed
    return loss, acc, throughput, elapsed


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp, distributed):
    model.eval()
    stats = torch.zeros(3, device=device)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=use_amp):
            out = model(x)
            loss = criterion(out, y)
        stats[0] += loss * x.size(0)
        stats[1] += (out.argmax(1) == y).sum()
        stats[2] += x.size(0)
    stats = reduce_sum(stats, distributed)
    return (stats[0] / stats[2]).item(), (stats[1] / stats[2]).item() * 100


def print_system_info(device, world):
    print("=" * 60)
    print(f"PyTorch {torch.__version__} | torchvision {torchvision.__version__}")
    print(f"Dispositivo: {device} | procesos: {world}")
    if torch.cuda.is_available():
        print(f"CUDA {torch.version.cuda} | cuDNN {torch.backends.cudnn.version()}")
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {p.name} ({p.total_memory / 1024**3:.1f} GB)")
    print("=" * 60)


def main():
    args = parse_args()
    require_nvidia_gpu()
    distributed, rank, world, local_rank = setup_distributed()
    is_main = rank == 0
    device = get_device(local_rank if distributed else args.gpu)
    use_amp = not args.no_amp
    # Optimizaciones NVIDIA: autotuning de cuDNN y TF32 en Tensor Cores (Ampere+)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(42 + rank)

    if is_main:
        print_system_info(device, world)

    train_set, test_set = build_datasets(args, is_main, distributed)
    train_sampler = DistributedSampler(train_set, shuffle=True) if distributed else None
    test_sampler = DistributedSampler(test_set, shuffle=False) if distributed else None
    train_loader = DataLoader(train_set, batch_size=args.batch_size,
                              shuffle=train_sampler is None, sampler=train_sampler,
                              num_workers=args.workers, pin_memory=True,
                              drop_last=True, persistent_workers=args.workers > 0)
    test_loader = DataLoader(test_set, batch_size=args.batch_size * 2,
                             sampler=test_sampler, num_workers=args.workers,
                             pin_memory=True, persistent_workers=args.workers > 0)

    model = build_model(args.arch).to(device, memory_format=torch.channels_last)
    if distributed:
        model = nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    if args.compile:
        model = torch.compile(model)

    # LR escalado linealmente con el batch global
    lr = args.lr * (args.batch_size * world) / 256
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9,
                                weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, epochs=args.epochs,
        steps_per_epoch=len(train_loader), pct_start=0.25)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    if is_main:
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"Modelo: {args.arch} ({n_params:.1f} M parámetros) | AMP: {use_amp}")
        print(f"Batch global: {args.batch_size * world} | LR: {lr:.3f} | "
              f"Datos: {'sintéticos' if args.fake_data else 'CIFAR-10'}")
        print("-" * 60)

    total_start = time.time()
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        tr_loss, tr_acc, ips, t = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler,
            device, use_amp, distributed)
        te_loss, te_acc = evaluate(model, test_loader, criterion, device,
                                   use_amp, distributed)
        if is_main:
            mem = ""
            if device.type == "cuda":
                mem = f" | mem {torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GB"
            print(f"Época {epoch:3d}/{args.epochs} | "
                  f"train loss {tr_loss:.3f} acc {tr_acc:5.2f}% | "
                  f"test loss {te_loss:.3f} acc {te_acc:5.2f}% | "
                  f"{ips:,.0f} img/s | {t:.1f}s{mem}")
            if te_acc > best_acc:
                best_acc = te_acc
                state = model.module if hasattr(model, "module") else model
                state = getattr(state, "_orig_mod", state)
                torch.save(state.state_dict(), args.save)

    if is_main:
        total = time.time() - total_start
        print("-" * 60)
        print(f"Tiempo total: {total / 60:.1f} min | Mejor acc test: {best_acc:.2f}%")
        print(f"Pesos guardados en: {args.save}")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
