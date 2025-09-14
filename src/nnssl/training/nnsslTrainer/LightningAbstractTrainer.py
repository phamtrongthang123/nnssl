import os
import random
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
from functools import partial
from multiprocessing import Pool
from time import time
from typing import Tuple, Union, get_args

import numpy as np
import pytorch_lightning as pl
import torch
from batchgenerators.dataloading.single_threaded_augmenter import (
    SingleThreadedAugmenter,
)
from batchgenerators.transforms.abstract_transforms import AbstractTransform
from batchgenerators.utilities.file_and_folder_operations import (
    isfile,
    join,
    load_json,
    maybe_mkdir_p,
    save_json,
)
from dynamic_network_architectures.architectures.abstract_arch import (
    AbstractDynamicNetworkArchitectures,
)
from loguru import logger
from torch import distributed as dist
from torch import nn
from torch.cuda.amp import GradScaler
from tqdm import tqdm

from nnssl.adaptation_planning.adaptation_plan import (
    DYN_ARCHITECTURE_PRESETS,
    AdaptationPlan,
)
from nnssl.architectures.get_network_by_name import get_network_by_name
from nnssl.architectures.get_network_from_plan import get_network_from_plans
from nnssl.data.dataloading.dataset import nnSSLDatasetBlosc2
from nnssl.data.raw_dataset import Collection
from nnssl.experiment_planning.experiment_planners.plan import ConfigurationPlan, Plan
from nnssl.paths import nnssl_preprocessed, nnssl_results
from nnssl.ssl_data.configure_basic_dummyDA import (
    configure_rotation_dummyDA_mirroring_and_inital_patch_size,
)
from nnssl.ssl_data.dataloading.data_loader_3d import (
    nnsslAnatDataLoader3D,
    nnsslDataLoader3D,
)
from nnssl.ssl_data.dataloading.utils import get_subject_identifiers
from nnssl.ssl_data.limited_len_wrapper import LimitedLenWrapper
from nnssl.training.logging.nnssl_logger import nnSSLLogger
from nnssl.training.lr_scheduler.polylr import PolyLRScheduler
from nnssl.utilities.default_n_proc_DA import get_allowed_n_proc_DA


class AbstractBaseTrainer(pl.LightningModule, ABC):
    def __init__(
        self,
        plan: Plan,
        configuration_name: str,
        fold: int,
        pretrain_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__()

        # ------ Saving all the init args into class variables for later access ------ #
        self.plan: Plan = plan
        # Just keep the configuration we are using. The rest just confuses downstream.
        self.plan.configurations = {
            configuration_name: plan.configurations[configuration_name]
        }
        self.config_plan: ConfigurationPlan = plan.configurations[configuration_name]
        self.configuration_name = configuration_name
        self.pretrain_json = pretrain_json
        self.fold = fold
        self.iimg_filters = []

        # ----------------------- Setting all the folder names. ---------------------- #
        self.preprocessed_dataset_folder_base = (
            join(nnssl_preprocessed, self.plan.dataset_name)
            if nnssl_preprocessed is not None
            else None
        )
        self.output_folder_base = (
            join(
                nnssl_results,
                self.plan.dataset_name,
                self.__class__.__name__
                + "__"
                + self.plan.plans_name
                + "__"
                + configuration_name,
            )
            if nnssl_results is not None
            else None
        )
        self.adaptation_json_plan = join(
            self.output_folder_base, "adaptation_plan.json"
        )
        self.output_folder = join(self.output_folder_base, f"fold_{fold}")

        self.preprocessed_dataset_folder = join(
            self.preprocessed_dataset_folder_base, self.config_plan.data_identifier
        )

        ### Some hyperparameters for you to fiddle with
        self.initial_lr = 1e-2
        self.weight_decay = 3e-5
        self.momentum = 0.99
        self.nesterov = True
        self.num_iterations_per_epoch = 250
        self.num_val_iterations_per_epoch = 50
        self.num_epochs = 1000
        self.total_batch_size = 2

        ### Dealing with labels/regions
        self.num_input_channels = 1  # -> self.initialize()
        self.num_output_channels = (
            1  # Assign later depending on the ssl training scheme.
        )
        self.network = None  # -> self._get_network()
        self.grad_scaler = GradScaler() if torch.cuda.is_available() else None
        self.loss = None  # -> self.initialize

        self.stop_at_nans = False

        ### Simple logging and folders
        timestamp = datetime.now()
        maybe_mkdir_p(self.output_folder)
        self.log_file = join(
            self.output_folder,
            "training_log_%d_%d_%d_%02.0d_%02.0d_%02.0d.txt"
            % (
                timestamp.year,
                timestamp.month,
                timestamp.day,
                timestamp.hour,
                timestamp.minute,
                timestamp.second,
            ),
        )
        self.logger_custom = nnSSLLogger()

        ### placeholders
        self.adaptation_plan: AdaptationPlan = None  # see initialize
        self._best_ema = None
        self.was_initialized = False
        self.recommended_downstream_patchsize = (160, 160, 160)

        # Print citation
        self.print_to_log_file(
            "\n#######################################################################\n"
            "Please cite the following paper when using nnU-Net:\n"
            "Isensee, F., Jaeger, P. F., Kohl, S. A., Petersen, J., & Maier-Hein, K. H. (2021). "
            "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation. "
            "Nature methods, 18(2), 203-211.\n"
            "#######################################################################\n",
            also_print_to_console=True,
            add_timestamp=False,
        )

    def _set_batch_size(self):
        if not self.is_ddp:
            # set batch size to what the plan says, leave oversample untouched
            logger.info(
                f"Not using DDP. Setting batch size for single gpu to {self.total_batch_size}."
            )
            self.batch_size = self.total_batch_size
        else:
            # batch size is distributed over DDP workers and we need to change oversample_percent for each worker
            batch_sizes = []

            world_size = dist.get_world_size()
            my_rank = dist.get_rank()
            logger.info(
                f"Using DDP. Total Batch size {self.total_batch_size} distributed across all {world_size} gpus."
            )

            global_batch_size = self.total_batch_size
            assert global_batch_size >= world_size, (
                "Cannot run DDP if the batch size is smaller than the number of "
                "GPUs... Duh."
            )

            assert global_batch_size >= world_size, (
                f"Cannot run DDP if the batch size ({global_batch_size}) is smaller than the number of GPUs ({world_size})... Duh."
            )

            batch_size_per_GPU = np.ceil(global_batch_size / world_size).astype(int)

            for rank in range(world_size):
                if (rank + 1) * batch_size_per_GPU > global_batch_size:
                    batch_size = batch_size_per_GPU - (
                        (rank + 1) * batch_size_per_GPU - global_batch_size
                    )
                else:
                    batch_size = batch_size_per_GPU

                batch_sizes.append(batch_size)

            logger.info("worker", my_rank, "batch_size", batch_sizes[my_rank])
            # self.print_to_log_file("worker", my_rank, "oversample", oversample_percents[my_rank])
            # self.print_to_log_file("worker", my_rank, "batch_size", batch_sizes[my_rank])

            self.batch_size = batch_sizes[my_rank]

    @staticmethod
    def _convert_numpy(obj: dict) -> dict:
        if isinstance(obj, dict):
            return {k: AbstractBaseTrainer._convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [AbstractBaseTrainer._convert_numpy(v) for v in obj]
        elif isinstance(obj, tuple):
            return tuple(AbstractBaseTrainer._convert_numpy(v) for v in obj)
        elif isinstance(
            obj, np.generic
        ):  # NumPy scalar (e.g., np.float32, np.int64, etc.)
            return obj.item()  # Convert to native Python type
        elif isinstance(obj, np.ndarray):
            return torch.from_numpy(obj)
        else:
            return obj

    @staticmethod
    def _test_load_weight(
        downstream_arch: AbstractDynamicNetworkArchitectures,
        pre_train_statedict: dict[str, torch.Tensor],
        adapt_plan: AdaptationPlan,
    ):
        """
        Tests if we can load the weights of the downstream arch given the pre-training statedict and the adaptation plan.
        Downstream one will have to fetch the specific pre-trained checkpoint.
        """
        # We simulate a user knowing where the to be loaded weight are located!
        key_to_encoder = downstream_arch.key_to_encoder
        key_to_stem = downstream_arch.key_to_stem

        encoder = downstream_arch.get_submodule(key_to_encoder)
        stem = downstream_arch.get_submodule(key_to_stem)

        # ------------------------------- REMAP Weights ------------------------------ #
        # We don't want to initialize the original architecture downstream, so we need to re-map the weights
        #   of the old encoder to the new encoder (same with stem)
        encoder_weights = {}
        stem_weights = {}
        for k, v in pre_train_statedict.items():
            if k.startswith(adapt_plan.key_to_encoder):
                new_k = k.replace(adapt_plan.key_to_encoder, "")
                if new_k.startswith("."):
                    new_k = new_k[1:]
                encoder_weights[new_k] = v
            elif k.startswith(adapt_plan.key_to_stem):
                new_k = k.replace(adapt_plan.key_to_stem, "")
                if new_k.startswith("."):
                    new_k = new_k[1:]
                stem_weights[new_k] = v
        # ------------------------------ Verify loading ------------------------------ #
        encoder.load_state_dict(encoder_weights)
        stem.load_state_dict(stem_weights)
        return

    @staticmethod
    def verify_adaptation_plans(
        adaptation_plan_dict: dict, configuration: str, state_dict: dict
    ):
        # ------------- Simulate re-creating the architecture downstream ------------- #
        # Pre-training architecture checkpoint
        #   Has the `key_to_encoder` and `key_to_stem` attributes
        pre_train_statedict = state_dict
        adapt_plan = AdaptationPlan.from_dict(adaptation_plan_dict)
        # Downstream Architecture derived from Pre-taining adaptation plan
        pretrain_config_plan_copy = deepcopy(
            adapt_plan.pretrain_plan.configurations[configuration]
        )
        # Override the patch size to match the input patch size the model received during pre-training
        if adapt_plan.architecture_plans.arch_class_name in get_args(
            DYN_ARCHITECTURE_PRESETS
        ):
            downstream_arch = get_network_from_plans(
                adapt_plan.architecture_plans.arch_class_name,
                arch_kwargs=asdict(adapt_plan.architecture_plans.arch_kwargs),
                arch_kwargs_req_import=adapt_plan.architecture_plans.arch_kwargs_requiring_import,
                input_channels=adapt_plan.pretrain_num_input_channels,
                output_channels=2,  # Some arbitrary choice
                deep_supervision=False,
                allow_init=False,  # Will be loaded from pre-trained weights, so does not matter!
            )
        else:
            downstream_arch = get_network_by_name(
                pretrain_config_plan_copy,
                adapt_plan.architecture_plans.arch_class_name,
                # This assures we can load the same weights -- May not be transferrable downstream because diff. in channels)
                adapt_plan.pretrain_num_input_channels,
                2,  # Number of output channels -- Does not matter (like e.g. decoder)
                encoder_only=False,
                deep_supervision=False,
                arch_kwargs=None,
            )
        # ------------------------- Simulate explicit loading ------------------------ #
        AbstractBaseTrainer._test_load_weight(
            downstream_arch, pre_train_statedict, adapt_plan
        )

    @abstractmethod
    def build_architecture_and_adaptation_plan(
        self,
        config_plan: ConfigurationPlan,
        num_input_channels: int,
        num_output_channels: int,
        *args,
        **kwargs,
    ) -> tuple[torch.nn.Module, AdaptationPlan]:
        """
        Define the architecture and provide details on how to adapt the pre-trained model to downstream applications.
        Pre-training may contain additional blocks we don't need downstream when fine-tuning.
        To not constrain upstream, each upstream defines which downstream architecture is intended for adaptation.
        Moreover, it HAS to provide the module path e.g. "encoder.stage.0.whatever".
        In the end the parameters at this location will be loaded into the encoder.
        IMPORTANT: This is verified before pre-training starts, so you have to make sure this works.

        There are several examples on how this happens for ResEncL and the PrimusM architectures throughout the codebase.
        """
        pass

    @abstractmethod
    def build_loss(self):
        pass

    @abstractmethod
    def train_step(self, batch: dict) -> dict:
        pass

    @abstractmethod
    def validation_step_custom(self, batch: dict) -> dict:
        pass

    def forward(self, x):
        """Forward pass through the network"""
        return self.network(x)

    def training_step(self, batch, batch_idx):
        """Lightning training step - wraps the custom train_step method"""
        result = self.train_step(batch)
        loss = result.get("loss", result) if isinstance(result, dict) else result
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        """Lightning validation step - wraps the custom validation_step method"""
        result = self.validation_step_custom(batch)
        loss = result.get("loss", result) if isinstance(result, dict) else result
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def train_dataloader(self):
        """Lightning dataloader hook for training"""
        if not hasattr(self, "_train_dataloader") or self._train_dataloader is None:
            self._train_dataloader, _ = self.get_dataloaders()
        return self._train_dataloader

    def val_dataloader(self):
        """Lightning dataloader hook for validation"""
        if not hasattr(self, "_val_dataloader") or self._val_dataloader is None:
            _, self._val_dataloader = self.get_dataloaders()
        return self._val_dataloader

    def configure_optimizers(self):
        """Lightning optimizer configuration"""
        if not self.was_initialized:
            self.initialize()

        optimizer = torch.optim.SGD(
            self.network.parameters(),
            self.initial_lr,
            weight_decay=self.weight_decay,
            momentum=self.momentum,
            nesterov=self.nesterov,
        )
        lr_scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return {"optimizer": optimizer, "lr_scheduler": lr_scheduler}

    def initialize(self):
        """Initialize the model - called automatically by Lightning"""
        if not self.was_initialized:
            self._set_batch_size()
            self.network: nn.Module
            self.adaptation_plan: AdaptationPlan
            self.network, self.adaptation_plan = (
                self.build_architecture_and_adaptation_plan(
                    self.config_plan, self.num_input_channels, self.num_output_channels
                )
            )
            save_json(self.adaptation_plan.serialize(), self.adaptation_json_plan)

            self.verify_adaptation_plans(
                self.adaptation_plan.serialize(),
                self.configuration_name,
                self.network.state_dict(),
            )

            # compile network for free speedup
            if self._do_i_compile():
                self.print_to_log_file("Using torch.compile...")
                self.network = torch.compile(self.network)

            self.loss = self.build_loss()
            self.was_initialized = True
        else:
            raise RuntimeError(
                "You have called self.initialize even though the trainer was already initialized. "
                "That should not happen."
            )

    # === UTILITY METHODS (keep these as they're domain-specific) ===

    def print_to_log_file(self, *args, also_print_to_console=True, add_timestamp=True):
        """Simplified logging - Lightning handles most logging automatically"""
        if add_timestamp:
            timestamp = time()
            dt_object = datetime.fromtimestamp(timestamp)
            args = (f"{dt_object}:", *args)

        if also_print_to_console:
            print(*args)

    def print_plans(self):
        if self.local_rank == 0:
            dct = deepcopy(self.plan.serialize())
            del dct["configurations"]
            self.print_to_log_file(
                f"\nThis is the configuration used by this "
                f"training:\nConfiguration name: {self.configuration_name}\n",
                asdict(self.config_plan),
                "\n",
                add_timestamp=False,
            )
            self.print_to_log_file(
                "These are the global plan.json settings:\n",
                dct,
                "\n",
                add_timestamp=False,
            )

    def get_existing_images(
        self, dataset: nnSSLDatasetBlosc2, n_processes: int = 12
    ) -> dict[str, dict[str, bool]]:
        # --------------------------- Remove broken images --------------------------- #
        img_dataset = dataset.image_dataset
        identifiers = dataset.image_identifiers
        #  dataset_dir: str, image_dataset: dict[str, IndependentImage],
        file_exist_check = partial(
            dataset.verify_file_exists,
            dataset_dir=dataset.dataset_dir,
            image_dataset=img_dataset,
        )
        n_processes = 1
        if n_processes > 1:
            with Pool(n_processes) as p:
                valid_images = p.map(file_exist_check, identifiers)
        else:
            valid_images = []
            for cnt, i in tqdm(
                enumerate(identifiers),
                disable=True
                if (("LSF_JOBID" in os.environ) or ("SLURM_JOB_ID" in os.environ))
                else False,
            ):
                if cnt + 1 % 10000 == 0:  # print every 10k images
                    if self.local_rank == 0:
                        self.print_to_log_file(
                            f"Checking image {cnt + 1} of {len(identifiers)}"
                        )
                        logger.info(f"Checking image {cnt + 1} of {len(identifiers)}")
                valid_images.append(
                    dataset.verify_file_exists(i, dataset.dataset_dir, img_dataset)
                )

        exist_status = {}
        for img_id, valid in zip(identifiers, valid_images):
            # dataset.image_identifiers.remove(img_id)
            exist_status[img_id] = {
                "image_pkl": valid[0],
                "anon": valid[1],
                "anat": valid[2],
            }

        return exist_status

    def get_tr_and_val_datasets(self):
        # create dataset split (We only have 'all' as splits anyway!)
        tr_subjects, val_subjects = self.do_split()

        # load the datasets for training and validation. Note that we always draw random samples so we really don't
        # care about distributing training cases across GPUs.
        collection = Collection.from_dict(self.pretrain_json)
        dataset_tr = nnSSLDatasetBlosc2(
            self.preprocessed_dataset_folder, collection, tr_subjects, self.iimg_filters
        )
        dataset_val = nnSSLDatasetBlosc2(
            self.preprocessed_dataset_folder,
            collection,
            val_subjects,
            self.iimg_filters,
        )

        logger.info(f"Train dataset contains {len(dataset_tr.image_dataset)} images.")
        logger.info(
            f"Validation dataset contains {len(dataset_val.image_dataset)} images."
        )

        # ---------------------- Check which images are existing --------------------- #
        # logger.info("Checking which images are existing...")
        # if not os.path.exists(join(self.preprocessed_dataset_folder_base, "valid_existing_imgs.json")):
        #     logger.info("No existing valid_existing_imgs.json found. Creating a new one.")
        #     existing_tr_imgs = self.get_existing_images(dataset_tr)
        #     existing_vl_imgs = self.get_existing_images(dataset_val)
        #     joint_existing_imgs = {**existing_tr_imgs, **existing_vl_imgs}
        #     save_json(joint_existing_imgs, join(self.preprocessed_dataset_folder_base, "valid_existing_imgs.json"))
        # else:
        #     logger.info("Existing valid_existing_imgs.json found. Loading from file...")
        #     joint_existing_imgs = load_json(join(self.preprocessed_dataset_folder_base, "valid_existing_imgs.json"))
        #
        # If a trainer wants to use masks he has to do their filtering by that.
        #   Here we only care about images and associated .pkl files.
        # logger.info("Removing non-existing images from datasets...")
        # existing_valid_img_ids = [k for k, v in joint_existing_imgs.items() if v["image_pkl"]]
        # tr_imgs_removed = self.keep_valid(existing_valid_img_ids, dataset_tr)
        # logger.info(f"Removed {tr_imgs_removed} non-existing images from train dataset.")
        # logger.info(f"Number of existing and valid training images: {len(dataset_tr.image_identifiers)}")
        # vl_imgs_removed = self.keep_valid(existing_valid_img_ids, dataset_val)
        # logger.info(f"Removed {vl_imgs_removed} non-existing images from train dataset.")
        # logger.info(f"Number of existing and valid training images: {len(dataset_val.image_identifiers)}")

        # ----------------------- Check which images are duplicates ----------------------- #
        # if os.path.exists(join(self.preprocessed_dataset_folder_base, "duplicate_image_ids.json")):
        #     duplicate_images = load_json(join(self.preprocessed_dataset_folder_base, "duplicate_image_ids.json"))
        #     duplicate_image_ids = [i["image_name"] for i in duplicate_images]
        #     # Removes in-place of the dataset_tr object!
        #     tr_imgs_removed = self.remove_duplicates(duplicate_image_ids, dataset_tr)
        #     logger.info(f"Removed {tr_imgs_removed} duplicate images from train dataset.")
        #     logger.info(f"Number of unique training images: {len(dataset_tr.image_identifiers)}")
        #     # Removes in-place of the dataset_val object!
        #     vl_imgs_removed = self.remove_duplicates(duplicate_image_ids, dataset_val)
        #     logger.info(f"Removed {vl_imgs_removed} duplicate images from val dataset.")
        #     logger.info(f"Number of unique validation images: {len(dataset_val.image_identifiers)}")

        # valid_images = load_json(join(self.preprocessed_dataset_folder_base, "valid_imgs.json"))
        # valid_image_ids = [i["image_name"] for i in valid_images]

        # # ----------------------- Check which images are valid (precomputed) ----------------------- #
        # tr_imgs_removed = self.keep_valid(valid_image_ids, dataset_tr)
        # logger.info(f"Removed {tr_imgs_removed} broken images from train dataset.")
        # logger.info(f"Number of valid training images: {len(dataset_tr.image_identifiers)}")
        # vl_imgs_removed = self.keep_valid(valid_image_ids, dataset_val)
        # logger.info(f"Removed {vl_imgs_removed} broken images from val dataset.")
        # logger.info(f"Number of valid validation images: {len(dataset_val.image_identifiers)}")

        return dataset_tr, dataset_val

    def get_dataloaders(self):
        # we use the patch size to determine whether we need 2D or 3D dataloaders. We also use it to determine whether
        # we need to use dummy 2D augmentation (in case of 3D training) and what our initial patch size should be
        patch_size = self.config_plan.patch_size
        (
            rotation_for_DA,
            do_dummy_2d_data_aug,
            initial_patch_size,
            mirror_axes,
        ) = configure_rotation_dummyDA_mirroring_and_inital_patch_size(patch_size)
        if do_dummy_2d_data_aug:
            self.print_to_log_file("Using dummy 2D data augmentation")

        # ------------------------ Training data augmentations ----------------------- #
        tr_transforms = self.get_training_transforms(
            patch_size,
            rotation_for_DA,
            mirror_axes,
            do_dummy_2d_data_aug,
            order_resampling_data=3,
            order_resampling_seg=1,
        )

        # ----------------------- Validation data augmentations ---------------------- #
        val_transforms = self.get_validation_transforms()

        dl_tr, dl_val = self.get_plain_dataloaders(initial_patch_size)

        allowed_num_processes = get_allowed_n_proc_DA()
        if allowed_num_processes == 0:
            mt_gen_train = SingleThreadedAugmenter(dl_tr, tr_transforms)
            mt_gen_val = SingleThreadedAugmenter(dl_val, val_transforms)
        else:
            mt_gen_train = LimitedLenWrapper(
                self.num_iterations_per_epoch,
                data_loader=dl_tr,
                transform=tr_transforms,
                num_processes=allowed_num_processes,
                num_cached=6,
                seeds=None,
                pin_memory=self.device_attr.type == "cuda",
                wait_time=0.02,
            )
            mt_gen_val = LimitedLenWrapper(
                self.num_val_iterations_per_epoch,
                data_loader=dl_val,
                transform=val_transforms,
                num_processes=max(1, allowed_num_processes // 2),
                num_cached=3,
                seeds=None,
                pin_memory=self.device_attr.type == "cuda",
                wait_time=0.02,
            )
        return mt_gen_train, mt_gen_val

    def interrupt_at_nans(self, losses: list[dict]):
        if self.stop_at_nans:
            threshold = 20
            nans = sum(
                [1 if np.isnan(loss_dict["loss"]) else 0 for loss_dict in losses]
            )
            if nans > threshold:
                raise RuntimeError(
                    f"More than {threshold} NaN's detected in loss. Aborting."
                )

    def get_plain_dataloaders(self, initial_patch_size: Tuple[int, ...]):
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        dl_tr = nnsslDataLoader3D(
            dataset_tr,
            self.batch_size,
            initial_patch_size,
            self.config_plan.patch_size,
            sampling_probabilities=None,
            pad_sides=None,
        )
        dl_val = nnsslDataLoader3D(
            dataset_val,
            self.batch_size,
            self.config_plan.patch_size,
            self.config_plan.patch_size,
            sampling_probabilities=None,
            pad_sides=None,
        )
        return dl_tr, dl_val

    def get_foreground_dataloaders(
        self,
        initial_patch_size: Tuple[int, ...],
        oversample_foreground_percent: float = 1.0,
    ):
        dataset_tr, dataset_val = self.get_tr_and_val_datasets()

        dl_tr = nnsslAnatDataLoader3D(
            dataset_tr,
            self.batch_size,
            initial_patch_size,
            self.config_plan.patch_size,
            sampling_probabilities=None,
            pad_sides=None,
            oversample_foreground_percent=oversample_foreground_percent,
        )
        dl_val = nnsslAnatDataLoader3D(
            dataset_val,
            self.batch_size,
            self.config_plan.patch_size,
            self.config_plan.patch_size,
            sampling_probabilities=None,
            pad_sides=None,
            oversample_foreground_percent=oversample_foreground_percent,
        )
        return dl_tr, dl_val

    # === DOMAIN-SPECIFIC DATASET AND DATALOADER METHODS ===

    @staticmethod
    @abstractmethod
    def get_training_transforms(
        patch_size: Union[np.ndarray, Tuple[int]],
        rotation_for_DA: dict,
        mirror_axes: Tuple[int, ...],
        do_dummy_2d_data_aug: bool,
        order_resampling_data: int = 3,
        order_resampling_seg: int = 1,
        border_val_seg: int = -1,
    ) -> AbstractTransform:
        pass

    @staticmethod
    @abstractmethod
    def get_validation_transforms() -> AbstractTransform:
        pass

    def _do_i_compile(self):
        return ("nnUNet_compile" in os.environ.keys()) and (
            os.environ["nnUNet_compile"].lower() in ("true", "1", "t")
        )

    def _save_debug_information(self):
        # saving some debug information
        if self.local_rank == 0:
            dct = {}
            for k in self.__dir__():
                if not k.startswith("__"):
                    if not callable(getattr(self, k)) or k in [
                        "loss",
                    ]:
                        dct[k] = str(getattr(self, k))
                    elif k in [
                        "network",
                    ]:
                        dct[k] = str(getattr(self, k).__class__.__name__)
                    else:
                        # print(k)
                        pass
                if k in ["dataloader_train", "dataloader_val"]:
                    if hasattr(getattr(self, k), "generator"):
                        dct[k + ".generator"] = str(getattr(self, k).generator)
                    if hasattr(getattr(self, k), "num_processes"):
                        dct[k + ".num_processes"] = str(getattr(self, k).num_processes)
                    if hasattr(getattr(self, k), "transform"):
                        dct[k + ".transform"] = str(getattr(self, k).transform)
            import subprocess

            hostname = subprocess.getoutput(["hostname"])
            dct["hostname"] = hostname
            torch_version = torch.__version__
            if self.device_attr.type == "cuda":
                gpu_name = torch.cuda.get_device_name()
                dct["gpu_name"] = gpu_name
                cudnn_version = torch.backends.cudnn.version()
            else:
                cudnn_version = "None"
            dct["device"] = str(self.device_attr)
            dct["torch_version"] = torch_version
            dct["cudnn_version"] = cudnn_version
            save_json(dct, join(self.output_folder, "debug.json"))

    @staticmethod
    def remove_duplicates(
        duplicate_image_names: list[str], dataset: nnSSLDatasetBlosc2
    ):
        pre_removal_len = len(dataset.image_identifiers)
        # Move to set to make this fast
        duplicate_image_set = set(duplicate_image_names)
        dataset.image_dataset = {
            k: v
            for k, v in dataset.image_dataset.items()
            if v.image_name not in duplicate_image_set
        }
        dataset.image_identifiers = list(dataset.image_dataset.keys())
        post_removal_len = len(dataset.image_identifiers)
        removed_images = pre_removal_len - post_removal_len

        return removed_images

    @staticmethod
    def keep_valid(
        valid_image_names: list[str], dataset: nnSSLDatasetBlosc2, n_processes=24
    ):
        # --------------------------- Remove broken images --------------------------- #
        pre_removal_len = len(dataset.image_identifiers)
        valid_image_names_set = set(valid_image_names)
        dataset.image_dataset = {
            k: v
            for k, v in list(dataset.image_dataset.items())
            if v.get_unique_id() in valid_image_names_set
        }
        dataset.image_identifiers = list(dataset.image_dataset.keys())
        post_removal_len = len(dataset.image_identifiers)
        removed_images = pre_removal_len - post_removal_len

        return removed_images

    def do_split(self):
        """
        The default split is a 5 fold CV on all available training cases. nnU-Net will create a split (it is seeded,
        so always the same) and save it as splits_final.pkl file in the preprocessed data directory.
        Sometimes you may want to create your own split for various reasons. For this you will need to create your own
        splits_final.pkl file. If this file is present, nnU-Net is going to use it and whatever splits are defined in
        it. You can create as many splits in this file as you want. Note that if you define only 4 splits (fold 0-3)
        and then set fold=4 when training (that would be the fifth split), nnU-Net will print a warning and proceed to
        use a random 80:20 data split.
        :return:
        """
        # if self.fold == "all":
        # if fold==all then we use all images for training and validation
        # There used to be a if/else for the case that we don't use all samples, but we only do self-supervised thingies,
        #   so we use all samples for training and validation
        splits_file_name = "splits_final.json"
        splits_file = join(self.preprocessed_dataset_folder_base, splits_file_name)
        if not isfile(splits_file):
            self.print_to_log_file("Creating new train-val split...")
            subject_identifiers = get_subject_identifiers(
                self.preprocessed_dataset_folder
            )
            assert len(subject_identifiers) != 0, "No subjects found. Aborting"
            subject_identifiers = sorted(subject_identifiers)
            n_val_subjects = min(1000, max(int(len(subject_identifiers) / 100), 5))
            rng = random.Random(12345)  # seed to guarantee same split always
            val_subjects = rng.sample(subject_identifiers, n_val_subjects)
            train_subjects = list(set(subject_identifiers) - set(val_subjects))
            splits = {"train": list(train_subjects), "val": list(val_subjects)}
            save_json(splits, splits_file)
        else:
            splits = load_json(splits_file)

        tr_subjects = splits["train"]
        val_subjects = splits["val"]
        return tr_subjects, val_subjects
