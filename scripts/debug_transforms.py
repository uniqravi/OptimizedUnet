"""
Debug script to check image and label shapes at each transform step.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

import torch
import SimpleITK as sitk
from monai.transforms import (
    Compose,
    LoadImaged,
    EnsureChannelFirstd,
    Orientationd,
    Spacingd,
    EnsureTyped,
    TransposeD,
    RandCropByPosNegLabeld,
)
from preprocessing.monai.transformation.load_with_sitk import SimpleITKRASReader
from preprocessing.monai.transformation.label_binary_transformation import BinarizeLabeld
import numpy as np

def show_meta_types(tag, obj):
    print(f"\n[{tag}] type:", type(obj).__name__)
    if hasattr(obj, "affine") and hasattr(obj, "meta"):  # MetaTensor
        print("  .affine:", type(obj.affine).__name__, obj.affine.dtype, tuple(obj.affine.shape))
        meta = obj.meta
    elif isinstance(obj, dict):                          # plain meta dict
        meta = obj
        print("  (dict meta: no .affine attr)")
    else:
        print("  (unknown object)")
        return

    for k in ("spacing","origin","direction","affine","original_affine","spatial_shape","space"):
        v = meta.get(k, None)
        if v is None:
            print(f"  meta['{k}']: MISSING")
        else:
            is_torch = torch.is_tensor(v)
            is_np = isinstance(v, np.ndarray)
            dtype = getattr(v, "dtype", None)
            shape = tuple(getattr(v, "shape", []))
            print(f"  meta['{k}']: {type(v).__name__} | torch? {is_torch} | numpy? {is_np} | dtype: {dtype} | shape: {shape}")


from monai.data import MetaTensor

def force_sync_label_meta(data):
    """
    Fix label MetaTensor metadata if EnsureTyped didn't attach it correctly.
    Must run AFTER EnsureTyped(track_meta=True) and BEFORE Orientationd/Spacingd.
    """
    img = data["image"]  # MetaTensor
    lab = data["label"]  # MetaTensor (or tensor)
    lmd = data.get("label_meta_dict", {})

    # 0) Make sure label is a MetaTensor
    if not isinstance(lab, MetaTensor):
        lab = MetaTensor(lab, affine=img.affine.clone())
        data["label"] = lab

    # 1) spacing
    if "spacing" not in lab.meta or lab.meta["spacing"] is None or isinstance(lab.meta["spacing"], str):
        if "spacing" in lmd:
            lab.meta["spacing"] = np.asarray(lmd["spacing"], dtype=np.float64)
        elif "spacing" in img.meta:
            lab.meta["spacing"] = img.meta["spacing"]

    # 2) affine
    need_reset_aff = (not hasattr(lab, "affine")) or lab.affine is None
    if not need_reset_aff:
        eye = torch.eye(4, dtype=img.affine.dtype, device=img.affine.device)
        need_reset_aff = torch.allclose(lab.affine, eye)

    if need_reset_aff:
        A = lmd.get("affine", img.affine)
        if not torch.is_tensor(A):
            A = torch.as_tensor(A, dtype=img.affine.dtype)
        lab.affine = A.clone()
        lab.meta["affine"] = lab.affine

    # 3) original_affine
    if "original_affine" not in lab.meta:
        if "original_affine" in lmd:
            oa = lmd["original_affine"]
            lab.meta["original_affine"] = oa if isinstance(oa, np.ndarray) else np.asarray(oa)
        elif "original_affine" in img.meta:
            lab.meta["original_affine"] = img.meta["original_affine"]

    # 4) spatial_shape
    if "spatial_shape" not in lab.meta:
        # label is (1,H,W,D) at this moment
        hwd = np.asarray(lab.shape[1:], dtype=np.int64)
        lab.meta["spatial_shape"] = hwd

    return data

def test_image_pipeline():
    # Test files
    image_path = "/Users/ravi/Downloads/PANTHER_Task2/ImagesTr/10307_0000.mha"
    label_path = "/Users/ravi/Downloads/PANTHER_Task2/LabelsTr/10307.mha"

    print("=" * 80)
    print("DEBUGGING IMAGE/LABEL SIZE MISMATCH")
    print("=" * 80)

    # Step 1: Load files directly with SimpleITK
    print("\n1. RAW FILE INSPECTION (SimpleITK):")
    print("-" * 80)
    img_sitk = sitk.ReadImage(image_path)
    lab_sitk = sitk.ReadImage(label_path)

    print(f"Image file:")
    print(f"  Size (x,y,z):    {img_sitk.GetSize()}")
    print(f"  Spacing (x,y,z): {img_sitk.GetSpacing()}")
    print(f"  Origin (x,y,z):  {img_sitk.GetOrigin()}")

    print(f"\nLabel file:")
    print(f"  Size (x,y,z):    {lab_sitk.GetSize()}")
    print(f"  Spacing (x,y,z): {lab_sitk.GetSpacing()}")
    print(f"  Origin (x,y,z):  {lab_sitk.GetOrigin()}")

    # Step 2: After loading with MONAI
    print("\n2. AFTER LOADING (LoadImaged + LoadLabelWithSITKd):")
    print("-" * 80)
    data = {"image": image_path, "label": label_path}

    load_tx = Compose([
        LoadImaged(keys=["image"], reader="ITKReader", image_only=False),
        LoadImaged(keys=["label"], reader=SimpleITKRASReader, image_only=False),
    ])
    data = load_tx(data)

    print(f"Image array shape: {data['image'].shape}")
    print(f"Image spacing:     {data['image_meta_dict'].get('spacing', 'N/A')}")
    print(f"Image meta dict:     {data['image_meta_dict']}")
    show_meta_types("image", data['image_meta_dict'])
    print(f"Label array shape: {data['label'].shape}")
    print(f"Label spacing:     {data['label_meta_dict'].get('spacing', 'N/A')}")
    print(f"Label meta dict:     {data['label_meta_dict']}")
    show_meta_types("label", data['label_meta_dict'])

    # Step 3: After EnsureChannelFirstd
    print("\n3. AFTER EnsureChannelFirstd:")
    print("-" * 80)
    channel_tx = EnsureChannelFirstd(keys=["image", "label"], channel_dim="no_channel")
    data = channel_tx(data)

    print(f"Image shape: {data['image'].shape}")
    print(f"Label shape: {data['label'].shape}")
    # Step 4: After Orientationd
    print("\n4. AFTER Ensure (RAS):")
    # ✅ Make MetaTensors *before* geometry ops so .meta/.affine are present and tracked
    data = EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.uint8), track_meta=True)(data)
    # data=force_sync_label_meta(data)

    print(f"Image shape: {data['image'].shape}")
    print(f"Image spacing: {data['image'].meta.get('spacing', 'N/A')}")
    print(f"Image meta tensor: {data['image'].meta}")
    print(f"Label shape: {data['label'].shape}")
    print(f"Label spacing: {data['label'].meta.get('spacing', 'N/A')}")
    print(f"Label meta tensor: {data['label'].meta}")

    # Step 4: After Orientationd
    print("\n4. AFTER Orientationd (RAS):")
    print("-" * 80)
    orient_tx = Orientationd(keys=["image", "label"], axcodes="RAS")
    data = orient_tx(data)

    print(f"Image shape: {data['image'].shape}")
    print(f"Image meta tensor: {data['image'].meta}")
    print(f"Label shape: {data['label'].shape}")
    print(f"Label meta tensor: {data['label'].meta}")

    # Step 5: After Spacingd (THE CULPRIT!)
    print("\n5. AFTER Spacingd (target: 1.0, 1.0, 2.0):")
    print("-" * 80)
    TARGET_SPACING = (1.0, 1.0, 2.0)
    # Step 3.5: make MetaTensors with tracked meta (critical!)

    spacing_tx = Spacingd(
        keys=["image", "label"],
        pixdim=TARGET_SPACING,
        mode=("bilinear", "nearest")
    )
    data = spacing_tx(data)

    print(f"Image shape: {data['image'].shape}")
    print(f"Image spacing: {data['image'].meta.get('spacing', 'N/A')}")
    print(f"Label shape: {data['label'].shape}")
    print(f"Label spacing: {data['label'].meta.get('spacing', 'N/A')}")

    print(f"\n⚠️  SIZE MISMATCH: {data['image'].shape} vs {data['label'].shape}")

    # Step 6: After TransposeD
    print("\n6. AFTER TransposeD (C,H,W,D) -> (C,D,H,W):")
    print("-" * 80)
    transpose_tx = TransposeD(keys=["image", "label"], indices=(0, 3, 1, 2))
    data = transpose_tx(data)

    print(f"Image shape: {data['image'].shape}")
    print(f"Label shape: {data['label'].shape}")

    # Step 7: After binarization and type conversion
    print("\n7. AFTER BinarizeLabeld + EnsureTyped:")
    print("-" * 80)
    binary_tx = BinarizeLabeld(keys=["label"], foreground_values=[2])
    data = binary_tx(data)

    type_tx = EnsureTyped(keys=["image", "label"], dtype=(torch.float32, torch.uint8), track_meta=True)
    data = type_tx(data)

    print(f"Image shape: {data['image'].shape}, dtype: {data['image'].dtype}")
    print(f"Label shape: {data['label'].shape}, dtype: {data['label'].dtype}")
    print(f"Image numel: {data['image'].numel()}")
    print(f"Label numel: {data['label'].numel()}")

    print("\n" + "=" * 80)
    print("DIAGNOSIS:")
    print("=" * 80)
    if data['image'].shape != data['label'].shape:
        print("❌ Image and label have DIFFERENT shapes after preprocessing!")
        print("   This will cause RandCropByPosNegLabeld to fail.")
        print("\n   ROOT CAUSE: Spacing metadata mismatch between image and label files")
        print("   SOLUTION: Manually resample label to match image size after Spacingd")
    else:
        print("✓ Image and label have matching shapes")

    print("=" * 80)


def visualize_randcrop_posneg_2d(patch_size=(3, 3)):
    """
    Quick visualization of RandCropByPosNegLabeld on a 2D 5x5 toy example.

    Args:
        patch_size: tuple[int, int] crop size in (H, W)
    """
    np.random.seed(0)
    torch.manual_seed(0)

    # Create a simple ramp image so every coordinate is unique
    base_image = np.arange(25, dtype=np.float32).reshape(5, 5)
    image = base_image[None, ...]  # add channel dimension -> (C, H, W)

    # Foreground occupies the central 3x3 square
    label = np.zeros((5, 5), dtype=np.int64)
    label[1:4, 1:4] = 1
    label = label[None, ...]  # (C, H, W)

    print("\n" + "=" * 60)
    print("RandCropByPosNegLabeld 2D sanity check")
    print("=" * 60)
    print("Input image (channel 0):")
    print("\n".join(" ".join(f"{val:2.0f}" for val in row) for row in base_image))
    print("\nInput foreground mask (channel 0):")
    print("\n".join(" ".join(str(val) for val in row) for row in label[0]))

    transform = RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        # image_key="image",
        spatial_size=patch_size,
        pos=3,
        neg=1,
        num_samples=4,
    )

    result = transform({"image": image, "label": label})
    samples = result if isinstance(result, list) else [result]

    print(f"\nRequested patch size: {patch_size}, samples returned: {len(samples)}")

    def print_patch(idx, img_patch, lbl_patch):
        if torch.is_tensor(img_patch):
            img_arr = img_patch.detach().cpu().numpy()
        else:
            img_arr = np.asarray(img_patch)
        if torch.is_tensor(lbl_patch):
            lbl_arr = lbl_patch.detach().cpu().numpy()
        else:
            lbl_arr = np.asarray(lbl_patch)
        img_np = img_arr[0]  # drop channel dim
        lbl_np = lbl_arr[0]
        top_left_value = img_np[0, 0]
        width = base_image.shape[1]
        origin_row = int(top_left_value // width)
        origin_col = int(top_left_value % width)
        has_fg = bool(lbl_np.max())

        print("\n--- Patch", idx, "---")
        print(f"Top-left coordinate in source image: (row={origin_row}, col={origin_col})")
        print(f"Contains foreground? {'yes' if has_fg else 'no'}")
        print("Image patch:")
        print("\n".join(" ".join(f"{val:2.0f}" for val in row) for row in img_np))
        print("Label patch:")
        print("\n".join(" ".join(str(val) for val in row) for row in lbl_np))

    for idx, sample in enumerate(samples, 1):
        print_patch(idx, sample["image"], sample["label"])

    print("\nDone.\n" + "=" * 60)


if __name__ == "__main__":
    visualize_randcrop_posneg_2d()
    # test_image_pipeline()
