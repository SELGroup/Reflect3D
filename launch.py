import argparse
import contextlib
import logging
import os
import sys
import shutil

try:
    import pandas as pd
    import matplotlib.pyplot as plt
    PLOT_LIBS_AVAILABLE = True
except ImportError:
    PLOT_LIBS_AVAILABLE = False

from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger


class ColoredFilter(logging.Filter):
    """
    A logging filter to add color to certain log levels.
    """

    RESET = "\033[0m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"

    COLORS = {
        "WARNING": YELLOW,
        "INFO": GREEN,
        "DEBUG": BLUE,
        "CRITICAL": MAGENTA,
        "ERROR": RED,
    }

    RESET = "\x1b[0m"

    def __init__(self):
        super().__init__()

    def filter(self, record):
        if record.levelname in self.COLORS:
            color_start = self.COLORS[record.levelname]
            record.levelname = f"{color_start}[{record.levelname}]"
            record.msg = f"{record.msg}{self.RESET}"
        return True

def plot_loss_curves_after_training(trainer, cfg):
    """
    读取 metrics.csv 文件并绘制指定的loss曲线图。
    此函数应由 rank_zero_only 进程调用。
    """
    plotting_cfg = cfg.get("plotting", {})
    if not plotting_cfg.get("enabled", False):
        return

    logging.getLogger("pytorch_lightning").info("训练结束，开始执行自动绘图...")
    
    if not PLOT_LIBS_AVAILABLE:
        logging.getLogger("pytorch_lightning").warning("绘图库 (pandas, matplotlib) 未安装，跳过绘图步骤。请运行 'pip install pandas matplotlib' 来安装它们。")
        return

    # 从 trainer 中找到 CSVLogger
    csv_logger = None
    if trainer.loggers is not None:
        for logger in trainer.loggers:
            if isinstance(logger, CSVLogger):
                csv_logger = logger
                break
    
    if not csv_logger:
        logging.getLogger("pytorch_lightning").warning("未找到CSVLogger，无法自动绘图。请在配置文件中启用CSVLogger。")
        return

    csv_file_path = os.path.join(csv_logger.save_dir, csv_logger.name, f"version_{csv_logger.version}", "metrics.csv")

    if not os.path.exists(csv_file_path):
        logging.getLogger("pytorch_lightning").warning(f"警告: 找不到 metrics.csv 文件于 '{csv_file_path}'，跳过绘图。")
        return

    try:
        df = pd.read_csv(csv_file_path)
    except Exception as e:
        logging.getLogger("pytorch_lightning").error(f"读取CSV文件时出错: {e}，跳过绘图。")
        return


    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(14, 8))


    losses_to_plot = plotting_cfg.get("losses_to_plot", [])
    x_axis = plotting_cfg.get("x_axis", "epoch")


    plot_count = 0
    for loss_name in losses_to_plot:
        if loss_name not in df.columns:
            logging.getLogger("pytorch_lightning").warning(f"警告: 在CSV文件中找不到列 '{loss_name}'，将跳过。")
            continue
        
        plot_data = df[[x_axis, loss_name]].dropna()
        if plot_data.empty:
            logging.getLogger("pytorch_lightning").warning(f"警告: 列 '{loss_name}' 没有有效数据，将跳过。")
            continue

        ax.plot(plot_data[x_axis], plot_data[loss_name], label=loss_name.replace('train/', ''))
        plot_count += 1

    if plot_count == 0:
        logging.getLogger("pytorch_lightning").info("没有可绘制的loss数据，不生成图表。")
        plt.close(fig)
        return


    title = f"{cfg.name} - Loss Curves"
    ax.set_xlabel(x_axis.capitalize(), fontsize=14)
    ax.set_ylabel('Loss Value', fontsize=14)
    ax.set_title(title, fontsize=18, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True)
    ax.set_yscale('log') 
    plt.tight_layout()

    
    output_path = os.path.join(os.path.dirname(csv_file_path), "loss_curves.png")
    try:
        fig.savefig(output_path, dpi=300)
        logging.getLogger("pytorch_lightning").info(f"✅ Loss曲线图已成功保存至: '{output_path}'")
    except Exception as e:
        logging.getLogger("pytorch_lightning").error(f"保存图像时出错: {e}")
    finally:
        plt.close(fig)



def main(args, extras) -> None:
    # set CUDA_VISIBLE_DEVICES if needed, then import pytorch-lightning
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env_gpus_str = os.environ.get("CUDA_VISIBLE_DEVICES", None)
    env_gpus = list(env_gpus_str.split(",")) if env_gpus_str else []
    selected_gpus = [0]

    # Always rely on CUDA_VISIBLE_DEVICES if specific GPU ID(s) are specified.
    # As far as Pytorch Lightning is concerned, we always use all available GPUs
    # (possibly filtered by CUDA_VISIBLE_DEVICES).
    devices = -1
    if len(env_gpus) > 0:
        # CUDA_VISIBLE_DEVICES was set already, e.g. within SLURM srun or higher-level script.
        n_gpus = len(env_gpus)
    else:
        selected_gpus = list(args.gpu.split(","))
        n_gpus = len(selected_gpus)
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    import pytorch_lightning as pl
    import torch
    from pytorch_lightning import Trainer
    from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
    # from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
    from pytorch_lightning.utilities.rank_zero import rank_zero_only

    if args.typecheck:
        from jaxtyping import install_import_hook

        install_import_hook("threestudio", "typeguard.typechecked")

    import threestudio
    from threestudio.systems.base import BaseSystem
    from threestudio.utils.callbacks import (
        CodeSnapshotCallback,
        ConfigSnapshotCallback,
        CustomProgressBar,
        ProgressCallback,
    )
    from threestudio.utils.config import ExperimentConfig, load_config
    from threestudio.utils.misc import get_rank
    from threestudio.utils.typing import Optional

    logger = logging.getLogger("pytorch_lightning")
    if args.verbose:
        logger.setLevel(logging.DEBUG)

    for handler in logger.handlers:
        if handler.stream == sys.stderr:  # type: ignore
            if not args.gradio:
                handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
                handler.addFilter(ColoredFilter())
            else:
                handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))

    # parse YAML config to OmegaConf
    cfg: ExperimentConfig
    cfg = load_config(args.config, cli_args=extras, n_gpus=n_gpus)

    # set a different seed for each device
    pl.seed_everything(cfg.seed + get_rank(), workers=True)

    dm = threestudio.find(cfg.data_type)(cfg.data)
    system: BaseSystem = threestudio.find(cfg.system_type)(
        cfg.system, resumed=cfg.resume is not None
    )
    system.set_save_dir(os.path.join(cfg.trial_dir, "save"))

    if args.gradio:
        fh = logging.FileHandler(os.path.join(cfg.trial_dir, "logs"))
        fh.setLevel(logging.INFO)
        if args.verbose:
            fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(fh)

    callbacks = []
    if args.train:
        callbacks += [
            ModelCheckpoint(
                dirpath=os.path.join(cfg.trial_dir, "ckpts"), **cfg.checkpoint
            ),
            LearningRateMonitor(logging_interval="step"),
            CodeSnapshotCallback(
                os.path.join(cfg.trial_dir, "code"), use_version=False
            ),
            ConfigSnapshotCallback(
                args.config,
                cfg,
                os.path.join(cfg.trial_dir, "configs"),
                use_version=False,
            ),
        ]
        if args.gradio:
            callbacks += [
                ProgressCallback(save_path=os.path.join(cfg.trial_dir, "progress"))
            ]
        else:
            callbacks += [CustomProgressBar(refresh_rate=1)]

    def write_to_text(file, lines):
        with open(file, "w") as f:
            for line in lines:
                f.write(line + "\n")

    loggers = []
    if args.train:
        # make tensorboard logging dir to suppress warning
        rank_zero_only(
            lambda: os.makedirs(os.path.join(cfg.trial_dir, "tb_logs"), exist_ok=True)
        )()
        loggers += [
            TensorBoardLogger(cfg.trial_dir, name="tb_logs"),
            CSVLogger(cfg.trial_dir, name="csv_logs"),
        ] + system.get_loggers()
        rank_zero_only(
            lambda: write_to_text(
                os.path.join(cfg.trial_dir, "cmd.txt"),
                ["python " + " ".join(sys.argv), str(args)],
            )
        )()

    trainer = Trainer(
        callbacks=callbacks,
        logger=loggers,
        inference_mode=False,
        accelerator="gpu",
        devices=devices,
        **cfg.trainer,
    )

    def set_system_status(system: BaseSystem, ckpt_path: Optional[str]):
        if ckpt_path is None:
            return
        ckpt = torch.load(ckpt_path, map_location="cpu")
        system.set_resume_status(ckpt["epoch"], ckpt["global_step"])

    if args.train:
        trainer.fit(system, datamodule=dm, ckpt_path=cfg.resume)
        
    
        rank_zero_only(plot_loss_curves_after_training)(trainer, cfg)

        trainer.test(system, datamodule=dm)
        if args.gradio:
            # also export assets if in gradio mode
            trainer.predict(system, datamodule=dm)
            
    elif args.validate:
        # manually set epoch and global_step as they cannot be automatically resumed
        set_system_status(system, cfg.resume)
        trainer.validate(system, datamodule=dm, ckpt_path=cfg.resume)
    elif args.test:
        # manually set epoch and global_step as they cannot be automatically resumed
        set_system_status(system, cfg.resume)
        trainer.test(system, datamodule=dm, ckpt_path=cfg.resume)
    elif args.export:
        set_system_status(system, cfg.resume)
        trainer.predict(system, datamodule=dm, ckpt_path=cfg.resume)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to config file")
    parser.add_argument(
        "--gpu",
        default="0,1",
        help="GPU(s) to be used. 0 means use the 1st available GPU. "
        "1,2 means use the 2nd and 3rd available GPU. "
        "If CUDA_VISIBLE_DEVICES is set before calling `launch.py`, "
        "this argument is ignored and all available GPUs are always used.",
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--train", action="store_true")
    group.add_argument("--validate", action="store_true")
    group.add_argument("--test", action="store_true")
    group.add_argument("--export", action="store_true")

    parser.add_argument(
        "--gradio", action="store_true", help="if true, run in gradio mode"
    )

    parser.add_argument(
        "--verbose", action="store_true", help="if true, set logging level to DEBUG"
    )

    parser.add_argument(
        "--typecheck",
        action="store_true",
        help="whether to enable dynamic type checking",
    )

    args, extras = parser.parse_known_args()

    if args.gradio:
        # FIXME: no effect, stdout is not captured
        with contextlib.redirect_stdout(sys.stderr):
            main(args, extras)
    else:
        main(args, extras)