import os
import os.path as osp

import torch
import torch.nn as nn

import sifra.models.cifar
import sifra.models.imagenet
import sifra.models.mnist


_TORCHVISION_CIFAR_MODELS = {"resnet50_torchvision"}


def get_net(modelname, modeltype, pretrained=None, **kwargs):
    if modeltype not in ["imagenet", "cifar"]:
        modeltype = "cifar"
    assert modeltype in ("mnist", "cifar", "imagenet")

    if pretrained is not None:
        return get_pretrainednet(modelname, modeltype, pretrained, **kwargs)

    model = eval("sifra.models.{}.{}".format(modeltype, modelname))(
        pretrained=None,
        **kwargs,
    )
    if "num_classes" in kwargs and modeltype == "imagenet":
        num_classes = kwargs["num_classes"]
        in_feat = model.last_linear.in_features
        model.last_linear = nn.Linear(in_feat, num_classes)
    return model


def get_pretrainednet(
    modelname,
    modeltype,
    pretrained="imagenet",
    num_classes=1000,
    **kwargs,
):
    # torchvision ResNet-50 owns its ImageNet checkpoint loading.  Do not
    # route it through the project's CIFAR-to-ImageNet key-copy mechanism.
    if (
        modeltype == "cifar"
        and modelname in _TORCHVISION_CIFAR_MODELS
        and pretrained == "imagenet"
    ):
        return getattr(sifra.models.cifar, modelname)(
            pretrained="imagenet",
            num_classes=num_classes,
            **kwargs,
        )

    model = eval("sifra.models.{}.{}".format(modeltype, modelname))(
        pretrained=None,
        num_classes=num_classes,
        **kwargs,
    )
    if modeltype == "imagenet" and num_classes != 1000:
        in_feat = model.last_linear.in_features
        model.last_linear = nn.Linear(in_feat, num_classes)

    if pretrained == "imagenet":
        pretrained_model = get_imagenet_pretrainednet(modelname, **kwargs)
        pretrained_state_dict = pretrained_model.state_dict()
    elif osp.exists(pretrained):
        checkpoint_path = None
        if osp.isdir(pretrained):
            for filename in os.listdir(pretrained):
                if ".pth.tar" in filename:
                    checkpoint_path = osp.join(pretrained, filename)
                    break
        elif ".pth.tar" in pretrained:
            checkpoint_path = pretrained

        if checkpoint_path is None:
            raise RuntimeError(
                "Checkpoint does not exist in directory '{}'".format(pretrained)
            )

        print("=> loading checkpoint '{}'".format(checkpoint_path))
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        pretrained_state_dict = checkpoint.get("state_dict", checkpoint)
        epoch = checkpoint.get("epoch", "unknown")
        best_test_acc = checkpoint.get("best_acc")
        if best_test_acc is None:
            print("=> loaded checkpoint (epoch {})".format(epoch))
        else:
            print(
                "=> loaded checkpoint (epoch {}, acc={:.2f})".format(
                    epoch,
                    best_test_acc,
                )
            )
    else:
        raise ValueError(
            "Currently only supported for imagenet or existing pretrained models"
        )

    copy_weights_(pretrained_state_dict, model.state_dict())
    return model


def get_imagenet_pretrainednet(modelname, **kwargs):
    valid_models = sifra.models.imagenet.__dict__.keys()
    assert modelname in valid_models, (
        "Model not recognized, Supported models = {}".format(valid_models)
    )
    return sifra.models.imagenet.__dict__[modelname](
        pretrained="imagenet",
        **kwargs,
    )


def copy_weights_(src_state_dict, dst_state_dict):
    n_params = len(src_state_dict)
    n_success = 0
    n_skipped = 0
    n_shape_mismatch = 0

    for src_param_name, src_param in src_state_dict.items():
        if src_param_name not in dst_state_dict:
            n_skipped += 1
            continue

        dst_param = dst_state_dict[src_param_name]
        if dst_param.data.shape == src_param.data.shape:
            dst_param.data.copy_(src_param.data)
            n_success += 1
        else:
            print(
                "Mismatch: {} ({} != {})".format(
                    src_param_name,
                    dst_param.data.shape,
                    src_param.data.shape,
                )
            )
            n_shape_mismatch += 1

    print(
        "=> # Success param blocks loaded = {}/{}, "
        "# Skipped = {}, # Shape-mismatch = {}".format(
            n_success,
            n_params,
            n_skipped,
            n_shape_mismatch,
        )
    )
