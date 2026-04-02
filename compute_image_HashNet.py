import torch
import numpy as np
import os
import argparse
from PIL import Image
import torchvision.transforms as transforms

from models.model_loader import load_model
from data.transform import query_transform


def compute_image_hash(model, image_path, device, code_length, use_normalize=True):

    img = Image.open(image_path).convert('RGB')
    
    if use_normalize:
        transform = query_transform()
        img_tensor = transform(img).unsqueeze(0)
        img_tensor = img_tensor.to(device)
    else:

        img = img.resize([224, 224])
        arr = np.array(img).astype(np.float32) / 255.0
        arr = arr * 2.0 - 1.0
        arr = arr.transpose(2, 0, 1).reshape([1, 3, 224, 224])
        img_tensor = torch.tensor(arr, dtype=torch.float32).to(device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        img_tensor = (img_tensor + 1.0) / 2.0
        img_tensor = (img_tensor - mean) / std

    model.eval()
    with torch.no_grad():
        hash_output = model(img_tensor)
        hash_code = hash_output.sign().cpu().numpy()[0]

    hash_binary = ((hash_code > 0).astype(int))
    
    return hash_code, hash_binary


def hash_to_string(hash_binary):
    return ''.join(map(str, hash_binary))


def hash_to_hex(hash_binary):
    hash_int = int(''.join(map(str, hash_binary)), 2)
    hash_hex = hex(hash_int)[2:]
    expected_length = (len(hash_binary) + 3) // 4
    hash_hex = hash_hex.zfill(expected_length)
    return hash_hex


def main():
    parser = argparse.ArgumentParser(description='Compute hash value for a single image using trained model')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to checkpoint file')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--code-length', type=int, default=128,
                       help='Hash code length')
    parser.add_argument('--arch', type=str, default='alexnet',
                       help='Model architecture (alexnet or vgg16)')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU ID (use -1 for CPU)')
    parser.add_argument('--output', type=str, default=None,
                       help='Output file to save hash value (optional)')
    parser.add_argument('--format', type=str, default='binary', choices=['binary', 'hex', 'both'],
                       help='Output format: binary (0/1 string), hex, or both')
    parser.add_argument('--use-normalize', action='store_true',
                       help='Use ImageNet normalize (default: False, same as attack code)')
    
    args = parser.parse_args()

    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        print(f"Using GPU: {args.gpu}")
    else:
        device = torch.device('cpu')
        print("Using CPU")

    if not os.path.exists(args.image):
        print(f"Error: Image file not found: {args.image}")
        return

    print("Loading model...")
    model = load_model(args.arch, args.code_length)

    print(f"Loading checkpoint from {args.checkpoint}...")
    if not os.path.exists(args.checkpoint):
        print(f"Error: Checkpoint file not found: {args.checkpoint}")
        return
    
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model'])
    model = model.to(device)
    model.eval()
    print("Model loaded successfully!")

    print(f"Computing hash for image: {args.image}")
    hash_code, hash_binary = compute_image_hash(
        model, args.image, device, args.code_length, use_normalize=args.use_normalize
    )

    print("\n" + "="*60)
    print("Hash Code Result")
    print("="*60)
    print(f"Image: {args.image}")
    print(f"Hash code length: {len(hash_binary)}")
    print(f"Hash code (values): {hash_code[:20]}... (showing first 20 values)")
    print()
    
    if args.format == 'binary' or args.format == 'both':
        hash_str = hash_to_string(hash_binary)
        print(f"Hash code (binary): {hash_str}")
        print()
    
    if args.format == 'hex' or args.format == 'both':
        hash_hex = hash_to_hex(hash_binary)
        print(f"Hash code (hex): {hash_hex}")
        print()

    num_ones = np.sum(hash_binary)
    num_zeros = len(hash_binary) - num_ones
    print(f"Statistics:")
    print(f"  Number of 1s: {num_ones}")
    print(f"  Number of 0s: {num_zeros}")
    print(f"  Ratio of 1s: {num_ones/len(hash_binary):.4f}")
    print("="*60)

    if args.output:
        with open(args.output, 'w') as f:
            f.write(f"Image: {args.image}\n")
            f.write(f"Hash code length: {len(hash_binary)}\n\n")
            if args.format == 'binary' or args.format == 'both':
                f.write(f"Binary: {hash_to_string(hash_binary)}\n")
            if args.format == 'hex' or args.format == 'both':
                f.write(f"Hex: {hash_to_hex(hash_binary)}\n")
            f.write(f"\nStatistics:\n")
            f.write(f"  Number of 1s: {num_ones}\n")
            f.write(f"  Number of 0s: {num_zeros}\n")
            f.write(f"  Ratio of 1s: {num_ones/len(hash_binary):.4f}\n")
        print(f"\nHash value saved to: {args.output}")


if __name__ == '__main__':
    main()

"""
python compute_image_HashNet.py --checkpoint checkpoints/imagenet-tc100_model_alexnet_code_128_alpha_1_map_1.0000.pt --image xxx.png --code-length 128 --arch alexnet 
"""

