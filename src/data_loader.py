"""MONAI transforms for the BraTS lab."""

import torch
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    LoadImaged,
    NormalizeIntensityd,
    Orientationd,
    RandCropByPosNegLabeld,
    ScaleIntensityd,
    ToTensord,

    # Data augmentations
    RandAffined,
    RandFlipd,
    RandGaussianNoised,
    RandGaussianSmoothd,
    RandShiftIntensityd,
    RandScaleIntensityd,
    RandAdjustContrastd,
)


CLASS_NAMES = ("edema", "non_enhancing_tumor", "enhancing_tumor")
DATA_CONFIG = {
    "label_classes": "0=background,1=edema,2=non_enhancing_tumor,3=enhancing_tumor",
    "data_normalization": "monai_scale_intensity_per_channel",
    "data_sampling": "monai_rand_crop_pos_neg_label",
    "data_augmentations": (
        "RandAffined ( prob=0.3, rotate_range=(0.15, 0.15), scale_range=(0.1, 0.1), mode=(bilinear, nearest), padding_mode=border )"
        "RandFlipd ( spatial_axis=0, prob=0.5 )"
        "RandFlipd ( spatial_axis=1, prob=0.5 )"
        "RandGaussianNoised ( prob=0.2, mean=0.0, std=0.01 )"
        "RandGaussianSmoothd ( prob=0.2, sigma_x=(0.5, 1.0), sigma_y=(0.5, 1.0) )"
        "RandShiftIntensityd ( offsets=0.1, prob=0.3 )"
        "RandScaleIntensityd ( factors=0.1, prob=0.3 )"
        "RandAdjustContrastd ( gamma=(0.7, 1.5), prob=0.3 )"
    ),
}


def _image_normalization(zscore_normalization):
    """Choose the baseline scaling or per-volume MRI z-score transform."""
    if zscore_normalization:
        # MRI channels are normalized independently from their nonzero
        # foreground voxels; zero-valued background stays zero.
        return NormalizeIntensityd(
            keys="image", nonzero=True, channel_wise=True,
        )
    return ScaleIntensityd(keys="image", channel_wise=True)


def basic_train_transforms(patch_size, patches_per_case):
    """Load images and masks, then ask MONAI to sample training patches."""
    steps = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        ScaleIntensityd(keys="image", channel_wise=True),
        RandCropByPosNegLabeld(
            keys=["image", "label"], label_key="label", spatial_size=patch_size,
            pos=1, neg=1, num_samples=patches_per_case,
        ),
    ]
    steps.append(ToTensord(keys="image", dtype=torch.float32))
    steps.append(ToTensord(keys="label", dtype=torch.int64))
    return Compose(steps)


def advanced_train_transforms(patch_size, patches_per_case, zscore_normalization=False):
    """Copy the basic loader and add augmentations at YOUR CODE HERE."""
    steps = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        _image_normalization(zscore_normalization),
        RandCropByPosNegLabeld(
            keys=["image", "label"], label_key="label", spatial_size=patch_size,
            pos=1, neg=1, num_samples=patches_per_case,
        ),

        # STEP 1 — YOUR CODE HERE. The paper changes the shape and position
        # of training patches with rotation, scaling, and mirroring. Apply
        # each spatial change to the MRI and its mask together so they stay
        # aligned (p. 17 and Appendix D).
        # It also varies MRI appearance with noise, blur, brightness,
        # contrast, and gamma. Apply intensity changes only to the image;
        # the mask must keep its class numbers.

        # Apply the same spatial transformation to image and label.
        RandAffined(
            keys=["image", "label"],
            prob=0.3,
            rotate_range=(0.15, 0.15, 0.15),
            scale_range=(0.1, 0.1, 0.1),
            mode=("bilinear", "nearest"),
            padding_mode="border",
        ),

        RandFlipd(
            keys=["image", "label"],
            spatial_axis=0,
            prob=0.5,
        ),

        RandFlipd(
            keys=["image", "label"],
            spatial_axis=1,
            prob=0.5,
        ),

        RandGaussianNoised(
            keys=["image"],
            prob=0.2,
            mean=0.0,
            std=0.01,
        ),

        RandGaussianSmoothd(
            keys=["image"],
            prob=0.2,
            sigma_x=(0.5, 1.0),
            sigma_y=(0.5, 1.0),
        ),

        # Brightness
        RandShiftIntensityd(
            keys=["image"],
            offsets=0.1,
            prob=0.3,
        ),

        # Contrast
        RandScaleIntensityd(
            keys=["image"],
            factors=0.1,
            prob=0.3,
        ),

        # Gamma
        RandAdjustContrastd(
            keys=["image"],
            gamma=(0.7, 1.5),
            prob=0.3,
        ),
    ]
    steps.append(ToTensord(keys="image", dtype=torch.float32))
    steps.append(ToTensord(keys="label", dtype=torch.int64))
    return Compose(steps)


def val_transforms(zscore_normalization=False):
    """Load the full image for sliding-window validation; do not crop."""
    steps = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        Orientationd(keys=["image", "label"], axcodes="RAS"),
        _image_normalization(zscore_normalization),
    ]
    steps.append(ToTensord(keys="image", dtype=torch.float32))
    steps.append(ToTensord(keys="label", dtype=torch.int64))
    return Compose(steps)
