import itertools
import math
import os
import socket
from tqdm import tqdm
from typing import Callable, Dict, List

import deepspeed
import ray
import torch
from transformers import get_scheduler
from datasets import Dataset

from marti.data.prompts_loader import PromptDatasetWithLabel
from marti.data.sft_loader import SFTDataset
from marti.models.actor import Actor
from marti.trainers.ppo.trainer import PPOTrainer
from marti.trainers.experience_maker import Experience, ExperienceMaker
from marti.helpers.distributed.deepspeed import DeepspeedStrategy
from marti.helpers.distributed.distributed_utils import init_process_group, torch_dist_barrier_and_cuda_sync
from marti.helpers.distributed.deepspeed_utils import offload_deepspeed_states, reload_deepspeed_states
from marti.helpers.common import get_physical_gpu_id
from marti.models.ray_launcher import BasePPORole


class ActorPPOTrainer(PPOTrainer):
    def __init__(
        self,
        *args,
        vllm_engines: List = None,
        remote_rm_url: List[str] = None,
        critic_train_remote: bool = False,
        actor_name: str = "marti",
        **kwargs,
    ):
        """PPOTrainer for ray.

        Args:
            vllm_engines (List, optional): vllm engines for text generation, if not specified, generate text by actor model directly. Defaults to None.
            critic_train_remote (bool, optional): whether this actor should triger corresponding critic model training. Defaults to False.
        """
        super().__init__(*args, **kwargs)
        self.remote_rm_url = remote_rm_url
        self.vllm_engines = vllm_engines
        self.critic_train_remote = critic_train_remote

        self.experience_maker = ExperienceMaker(
            self.actor,
            self.critic,
            self.reward_model,
            self.initial_model,
            self.prompt_max_len,
            self.kl_ctl,
            self.strategy,
            self.remote_rm_url,
            packing_samples=self.strategy.args.packing_samples,
        )

        # Init torch group for weights sync
        backend = getattr(self.strategy.args, "vllm_sync_backend", "nccl")
        self.use_cuda_ipc = False
        if backend == "nccl" and self.args.colocate_all_models:
            self.use_cuda_ipc = True

        # Create torch group with deepspeed rank 0 and all vllm ranks
        # to update vllm engine's weights after each training stage.
        #
        # Say we have 3 vllm engines and eache of them has 4 GPUs,
        # then the torch group is:
        # [    0,      1, 2, 3, 4,  5, 6, 7, 8,  9, 10, 11, 12]
        # |ds rank 0 |  engine-0  |  engine-1  |   engine-2   |
        #
        # For ZeRO-1/2:
        #   1. Broadcast parameters from rank 0 to all vllm engines
        # For ZeRO-3:
        #   1. AllGather paramters to rank 0
        #   2. Broadcast parameters from rank 0 to all vllm engines
        if self.vllm_engines is not None and not self.use_cuda_ipc and torch.distributed.get_rank() == 0:
            master_address = ray._private.services.get_node_ip_address()
            with socket.socket() as sock:
                sock.bind(("", 0))
                master_port = sock.getsockname()[1]
            # master_address = os.environ.get("MASTER_ADDR", ray._private.services.get_node_ip_address())
            # # master_address = "dlc1gbif47ch01av-master-0"
            # with socket.socket() as sock:
            #     sock.bind(("", 0))
            #     master_port = int(os.environ.get("MASTER_PORT", sock.getsockname()[1]))
            
            vllm_num_engines, vllm_tensor_parallel_size = (
                self.strategy.args.vllm_num_engines,
                self.strategy.args.vllm_tensor_parallel_size,
            )
            world_size = vllm_num_engines * vllm_tensor_parallel_size + 1

            use_ray = getattr(self.strategy.args, "vllm_sync_with_ray", False)
            backend = getattr(self.strategy.args, "vllm_sync_backend", "nccl")
            # https://github.com/OpenRLHF/OpenRLHF/issues/313
            import vllm

            from packaging.version import Version
            if vllm.__version__ != "0.4.2" and Version(vllm.__version__) < Version("0.6.4"):
                backend = "gloo"
                print(
                    "Warning: using --vllm_sync_backend=gloo for `not vLLM version == 0.4.2 and not vllm.__version__ >= 0.6.4`"
                )

            refs = [
                engine.init_process_group.remote(
                    master_address,
                    master_port,
                    i * vllm_tensor_parallel_size + 1,
                    world_size,
                    actor_name,
                    backend=backend,
                    use_ray=use_ray
                )
                for i, engine in enumerate(self.vllm_engines)
            ]
            if use_ray:
                import ray.util.collective as collective

                collective.init_collective_group(world_size=world_size, rank=0, backend=backend, group_name=actor_name)
                self._model_update_group = actor_name

            else:
                self._model_update_group = init_process_group(
                    backend=backend,
                    init_method=f"tcp://{master_address}:{master_port}",
                    world_size=world_size,
                    rank=0,
                    group_name=actor_name,
                )

            ray.get(refs)

        torch_dist_barrier_and_cuda_sync()

    def ppo_train(self, global_steps):
        # 1. ensure all experience makers done
        self.experience_maker.flush()
        torch.distributed.barrier()

        # 2. triger remote critic model training
        if self.critic_train_remote:
            if self.args.deepspeed_enable_sleep:
                ray.get(self.critic.reload_states.remote())
            
            critic_status_ref = self.critic.fit.remote()
            if self.args.colocate_all_models or self.args.deepspeed_enable_sleep:
                ray.get(critic_status_ref)
            
            if self.args.deepspeed_enable_sleep:
                ray.get(self.critic.offload_states.remote())

        # 3. actor model training
        if global_steps > self.freezing_actor_steps:
            if self.args.deepspeed_enable_sleep:
                self.reload_states()
            
            torch.cuda.empty_cache()
            if self.args.training_mode == "sft":
                status = self.sft_train(global_steps)
            else:
                status = super().ppo_train(global_steps)
            self.replay_buffer.clear()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

            if self.args.deepspeed_enable_sleep:
                self.offload_states()

            # 4. broadcast weights to vllm engines
            if self.vllm_engines is not None:
                # torch.distributed.barrier()
                self._broadcast_to_vllm()
        else:
            status = {}

        # 5. wait remote critic model training done
        if self.critic_train_remote and not self.args.deepspeed_enable_sleep:
            status.update(ray.get(critic_status_ref))
        torch.distributed.barrier()

        return status

    def reload_states(self):
        reload_deepspeed_states(self.actor.model)

    def offload_states(self):
        offload_deepspeed_states(self.actor.model)

    def sft_train(self, global_steps):
        status_list = []
        status_mean = {}
        for epoch in range(self.max_epochs):
            pbar = tqdm(
                self.pretrain_dataloader,
                desc=f"Train epoch [{epoch + 1}/{self.max_epochs}]",
                disable=not self.strategy.is_rank_0(),
            )
            for data in pbar:
                status = self.training_step_actor_supervised(data)
                status = self.strategy.all_reduce(status)

                status_list.append(status)
                pbar.set_postfix(status)

        if status_list:
            status_mean = status_list[0]
            for m in status_list[1:]:
                for k, v in m.items():
                    status_mean[k] += v
            for k in status_mean.keys():
                status_mean[k] /= len(status_list)

        # TODO: refer to https://github.com/huggingface/trl/issues/2840#issuecomment-2662747485
        for param in self.actor.model.parameters():
            param.ds_active_sub_modules.clear()
        return status_mean

    def training_step(self, experience: Experience, global_steps) -> Dict[str, float]:
        return self.training_step_actor(experience)

    def training_step_actor_supervised(self, data) -> Dict[str, float]:
        self.actor.train()
        # data = next(self.pretrain_dataloader)
        inputs = data[1].squeeze(1).to(torch.cuda.current_device())
        attention_mask = data[2].squeeze(1).to(torch.cuda.current_device())
        label = torch.where(
            attention_mask.bool(),
            inputs,
            self.ptx_loss_fn.IGNORE_INDEX,
        )

        output = self.actor(inputs, attention_mask=attention_mask, return_output=True)
        ptx_log_probs = output["logits"]

        # loss function
        ptx_loss = self.ptx_loss_fn(ptx_log_probs, label)
        # mixtral
        if self.aux_loss:
            aux_loss = output.aux_loss
        else:
            aux_loss = 0
        total_loss = ptx_loss + aux_loss * self.args.aux_loss_coef
        
        self.strategy.backward(total_loss, self.actor, self.actor_optim)
        self.strategy.optimizer_step(self.actor_optim, self.actor, self.actor_scheduler, name="actor")

        if self.ema_model:
            self.strategy.moving_average(self.actor, self.ema_model, self.ema_beta, "cpu")

        status = {
            "sft_loss": total_loss.item(),
            "actor_lr": self.actor_scheduler.get_last_lr()[0]
        }
        return status

    def _translate_peft_name(self, name):
        """Translate PEFT parameter name to vLLM-compatible name.

        PEFT wraps model as PeftModel → base_model.model.<original_name>.
        After merge_adapter(), base layer weights are at:
          base_model.model.model.layers.0.self_attn.q_proj.base_layer.weight
        We strip the PEFT prefix and base_layer wrapper.
        """
        # Strip PEFT wrapper prefix
        vllm_name = name
        if vllm_name.startswith('base_model.model.'):
            vllm_name = vllm_name[len('base_model.model.'):]
        # Handle base_layer wrapper: ...q_proj.base_layer.weight → ...q_proj.weight
        vllm_name = vllm_name.replace('.base_layer.', '.')
        return vllm_name

    def _is_lora_model(self):
        """Check if the underlying model uses LoRA."""
        model = self.actor.model.module
        return hasattr(model, 'peft_config')

    def _broadcast_to_vllm(self):
        if self.args.vllm_enable_sleep:
            from marti.models.vllm.engine import batch_vllm_engine_call
            batch_vllm_engine_call(self.vllm_engines, "wake_up")

        use_prefix_cache = getattr(self.args, "enable_prefix_caching", False)
        cache_reset_refs = []
        if use_prefix_cache and torch.distributed.get_rank() == 0:
            # clear prefix cache
            for engine in self.vllm_engines:
                cache_reset_refs.append(engine.reset_prefix_cache.remote())

        # avoid OOM
        torch.cuda.empty_cache()
        model = self.actor.model.module
        is_lora = self._is_lora_model()

        from marti.optimizer_slots import merged_weight
        layers = {}
        if is_lora:
            layers = {id(m.base_layer.weight): m for m in model.modules()
                      if hasattr(m, "lora_A") and hasattr(m, "get_delta_weight")}
            if not layers:
                raise RuntimeError("missing LoRA projections")
        params = [(n,p) for n,p in model.named_parameters() if not (is_lora and "lora_" in n)]

        if is_lora and model.config.model_type == "qwen3_5_text" and not self.args.vllm_enable_sleep:
            # Both engines start from the same frozen checkpoint. Keep the
            # original mixed-precision GDN parameters intact across swaps.
            params = [(n,p) for n,p in params if id(p) in layers]
            if len(params) != len(layers):
                raise RuntimeError("incomplete adapter projection mapping")

        def _broadcast_param(param, vllm_name, count, num_params):
            use_ray = getattr(self.args, "vllm_sync_with_ray", False)
            # Fire all vllm engines for broadcast
            if torch.distributed.get_rank() == 0:
                shape = param.shape
                refs = [
                    engine.update_weight.remote(vllm_name, dtype=param.dtype, shape=shape, empty_cache=count == num_params)
                    for engine in self.vllm_engines
                ]

                if use_ray:
                    import ray.util.collective as collective
                    collective.broadcast(param.data, 0, group_name=self._model_update_group)
                else:
                    torch.distributed.broadcast(param.data, 0, group=self._model_update_group)
                ray.get(refs)

        def _handle_cuda_ipc(param, vllm_name, count, num_params):
            from torch.multiprocessing.reductions import reduce_tensor

            weight = param.data.clone()
            ipc_handle = reduce_tensor(weight)

            ipc_handle = {get_physical_gpu_id(): ipc_handle}
            ipc_handle_list = [None] * torch.distributed.get_world_size()
            torch.distributed.all_gather_object(ipc_handle_list, ipc_handle)

            if torch.distributed.get_rank() == 0:
                ipc_handles = {}
                for d in ipc_handle_list:
                    ipc_handles.update(d)

                shape = param.shape
                refs = [
                    engine.update_weight_cuda_ipc.remote(
                        vllm_name,
                        dtype=param.dtype,
                        shape=shape,
                        ipc_handles=ipc_handles,
                        empty_cache=count == num_params,
                    )
                    for engine in self.vllm_engines
                ]
                ray.get(refs)
            torch_dist_barrier_and_cuda_sync()

        broadcast = _handle_cuda_ipc if self.use_cuda_ipc else _broadcast_param
        for count,(name,param) in enumerate(params,1):
            layer = layers.get(id(param))
            gather = [param] if layer is None else list(layer.parameters())
            with deepspeed.zero.GatheredParameters(gather, enabled=self.strategy.args.zero_stage == 3):
                value = param if layer is None else merged_weight(param, layer)
                broadcast(value, self._translate_peft_name(name) if is_lora else name, count, len(params))
                del value

        if cache_reset_refs:
            ray.get(cache_reset_refs)
        torch.cuda.empty_cache()
        torch_dist_barrier_and_cuda_sync()

        if self.args.vllm_enable_sleep:
            batch_vllm_engine_call(self.vllm_engines, "sleep")

    def _save_checkpoint(self, args, tag, client_states):
        # call remote critic
        if self.critic_train_remote:
            ref = self.critic.save_checkpoint.remote(tag)
        self.strategy.save_ckpt(
            self.actor.model,
            os.path.join(args.ckpt_path, "_" + self.rolename),
            tag,
            args.max_ckpt_num,
            args.max_ckpt_mem,
            client_states,
        )
        # wait
        if self.critic_train_remote:
            ray.get(ref)


@ray.remote(num_gpus=1)
class ActorModelRayActor(BasePPORole):
    @property
    def args(self):
        return self.strategy.args

    def init_model_from_pretrained(self, 
        strategy: DeepspeedStrategy,
        pretrain, 
        max_steps,
        rolename="actor",
        eos_token_id=-1):
        args = strategy.args
        self._setup_distributed(strategy)
        self.rolename = rolename
        self.eos_token_id = eos_token_id

        actor = Actor(
            pretrain,
            use_flash_attention_2=strategy.args.flash_attn,
            use_sdpa=getattr(strategy.args, "use_sdpa", False),
            bf16=strategy.args.bf16,
            load_in_4bit=strategy.args.load_in_4bit,
            lora_rank=strategy.args.lora_rank,
            lora_alpha=strategy.args.lora_alpha,
            target_modules=strategy.args.target_modules,
            lora_dropout=strategy.args.lora_dropout,
            ds_config=strategy.get_ds_train_config(is_actor=True),
            packing_samples=strategy.args.packing_samples,
        )

        if args.enable_ema:
            ema_model = Actor(
                pretrain,
                use_flash_attention_2=strategy.args.flash_attn,
                use_sdpa=getattr(strategy.args, "use_sdpa", False),
                bf16=strategy.args.bf16,
                load_in_4bit=strategy.args.load_in_4bit,
                ds_config=strategy.get_ds_eval_config(offload=True),
                packing_samples=strategy.args.packing_samples,
            )
        else:
            ema_model = None

        # configure optimizer
        actor_optim = strategy.create_optimizer(
            actor, lr=args.actor_learning_rate, betas=strategy.args.adam_betas, weight_decay=args.l2
        )

        scheduler_name = getattr(args, "actor_scheduler", "cosine_with_min_lr")
        if hasattr(args, "schedule_rollouts"):
            from marti.capo import update_plan
            self.expected_updates, max_steps = update_plan(args)
        actor_scheduler = get_scheduler(
            scheduler_name,
            actor_optim,
            num_warmup_steps=getattr(args, "actor_warmup_updates", math.ceil(max_steps * args.lr_warmup_ratio)),
            num_training_steps=max_steps,
            scheduler_specific_kwargs={"min_lr": args.actor_learning_rate * 0.1} if scheduler_name == "cosine_with_min_lr" else {},
        )

        if args.gradient_checkpointing:
            actor.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": args.gradient_checkpointing_use_reentrant}
            )

        # prepare models/optimizers...
        self.actor, self.actor_optim, self.actor_scheduler = strategy.prepare(
            (actor, actor_optim, actor_scheduler),
            is_rlhf=True,
        )

        if ema_model:
            ema_model._offload = True
            self.ema_model = strategy.prepare(ema_model, is_rlhf=True)
        else:
            self.ema_model = None

        # load checkpoint
        ckpt_path = os.path.join(args.ckpt_path, "_" + self.rolename)
        if args.load_checkpoint and os.path.exists(ckpt_path):
            _, states = strategy.load_ckpt(self.actor.model, ckpt_path)
            # pass

        # initial offload
        if args.deepspeed_enable_sleep:
            offload_deepspeed_states(self.actor.model)

    def init_trainer(self, 
        critic_model: ray.actor.ActorHandle,
        initial_model: ray.actor.ActorHandle,
        reward_model: List[ray.actor.ActorHandle],
        remote_rm_url: List[str] = None,
        vllm_engines: List[ray.actor.ActorHandle] = None,
        critic_train_remote: bool = False):
        """Train actor model with prompt datasets."""
        strategy = self.strategy
        args = self.strategy.args
        # configure Trainer
        self.trainer = ActorPPOTrainer(
            strategy,
            self.actor,
            critic_model,
            reward_model,
            initial_model,
            actor_name=self.rolename,
            ema_model=self.ema_model,
            actor_optim=None,
            critic_optim=None,
            actor_scheduler=self.actor_scheduler,
            critic_scheduler=None,
            remote_rm_url=remote_rm_url,
            vllm_engines=vllm_engines,
            max_epochs=args.max_epochs,
            micro_train_batch_size=args.micro_train_batch_size,
            micro_rollout_batch_size=args.micro_rollout_batch_size,
            gradient_checkpointing=args.gradient_checkpointing,
            critic_train_remote=critic_train_remote,
            prompt_max_len=args.prompt_max_len,
            value_clip=args.value_clip,
            eps_clip=args.eps_clip,
            gamma=args.gamma,
            lambd=args.lambd,
            init_kl_coef=args.init_kl_coef,
            kl_target=args.kl_target,
            ema_beta=0.992,
            ptx_coef=args.ptx_coef,
            max_norm=args.max_norm,
            rolename=self.rolename,
            eos_token_id=self.eos_token_id
        )

        # broadcast checkpoint
        ckpt_path = os.path.join(args.ckpt_path, "_" + self.rolename)
        if args.load_checkpoint and os.path.exists(ckpt_path) and not vllm_engines is None:
            torch.distributed.barrier()
            self.trainer._broadcast_to_vllm()

    def create_pretrain_dataloader(self, pretrain_dataset: Dataset):
        pretrain_dataloader = self.strategy.setup_dataloader(
                    pretrain_dataset,
                    self.strategy.args.micro_train_batch_size,
                    True,
                    True,
                    pretrain_dataset.collate_fn,
        )
        if self.strategy.args.training_mode in ["both", "mix", "rl"]:
            pretrain_dataloader = itertools.cycle(
                iter(
                    pretrain_dataloader
                )
            )
        return pretrain_dataloader

    def fit(self, steps, samples_ref, pretrain_dataset=None):
        torch.cuda.empty_cache()
        if pretrain_dataset is not None:
            self.trainer.pretrain_dataloader = self.create_pretrain_dataloader(pretrain_dataset)
        start_updates = self.actor.model.global_steps
        status = self.trainer.fit(steps, samples_ref)
        if hasattr(self, "expected_updates"):
            actual = self.actor.model.global_steps - start_updates
            if actual != self.expected_updates:
                raise RuntimeError(f"expected {self.expected_updates} actor updates, got {actual}")
        self.trainer.pretrain_dataloader = None
        status["agent"] = self.rolename
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        return status

    def save_model(self, save_path=None):
        args = self.strategy.args

        # save model checkpoint after fitting on only rank0
        self.strategy.save_model(
            self.ema_model if args.enable_ema else self.actor,
            None,
            save_path if save_path is not None else args.save_path,
        )

    def _is_lora_model(self):
        """Check if the underlying model uses LoRA."""
        model = self.actor.model.module
        return hasattr(model, 'peft_config')

    def get_state_dict(self):
        """
        Collect the state dict from this actor worker.

        - LoRA enabled: returns only adapter weights (lora_A, lora_B), ~1% of full model.
          This ensures evolution (merge/perturbation) only modifies adapter weights,
          keeping the frozen base model intact.
        - LoRA disabled: returns full model weights.

        Handles DeepSpeed ZeRO-3 by gathering all parameters.
        Returns: {param_name: tensor} on CPU
        """
        state_dict = {}
        model = self.actor.model.module
        is_lora = self._is_lora_model()

        for name, param in model.named_parameters():
            # LoRA: skip frozen base model, only collect adapter params
            if is_lora and 'lora_' not in name:
                continue

            with deepspeed.zero.GatheredParameters(
                [param], enabled=self.args.zero_stage == 3
            ):
                state_dict[name] = param.data.clone().cpu()

        return state_dict

    def load_state_dict(self, new_state_dict):
        """
        Load a new state dict into this actor worker.

        - LoRA enabled: only loads adapter weights (matching lora_A/lora_B params).
          Frozen base model weights are untouched.
        - LoRA disabled: loads all matching parameters.

        Handles DeepSpeed ZeRO-3 by gathering parameters before copying.

        Args:
            new_state_dict: {param_name: tensor} to load
        """
        model = self.actor.model.module
        is_lora = self._is_lora_model()

        for name, param in model.named_parameters():
            # LoRA: skip frozen base model, only load adapter params
            if is_lora and 'lora_' not in name:
                continue

            if name in new_state_dict:
                with deepspeed.zero.GatheredParameters(
                    [param], enabled=self.args.zero_stage == 3
                ):
                    new_data = new_state_dict[name].to(param.device)
                    param.data.copy_(new_data)

        # Broadcast updated weights to vLLM engines
        if hasattr(self, 'trainer') and self.trainer is not None:
            self.trainer._broadcast_to_vllm()
        elif hasattr(self, '_broadcast_to_vllm'):
            self._broadcast_to_vllm()

    def begin_policy(self, aid, weights, decay=None):
        from marti.optimizer_slots import PolicySlots
        if not hasattr(self, "policy_slots"):
            self.policy_slots = PolicySlots(self.actor.model, self.actor_scheduler)
        self.load_adapter(weights)
        self.policy_slots.begin(aid)
        self.trainer.sensitivity = None
        if decay is not None:
            from marti.sensitivity import Sensitivity
            if not hasattr(self, "sensitivities"):
                self.sensitivities = {}
            self.trainer.sensitivity = self.sensitivities.setdefault(aid, Sensitivity(decay))

    def sensitivity_snapshot(self, aid):
        return self.sensitivities[aid].snapshot()

    def finish_policy(self, aid):
        self.trainer.sensitivity = None
        self.policy_slots.finish(aid)
        return self.save_adapter()

    def reset_policy(self, aid):
        getattr(self, "sensitivities", {}).pop(aid, None)
        self.policy_slots.reset(aid)

    def load_adapter(self, adapter_state_dict):
        """Load a LoRA adapter's weights into the shared model.

        For shared DeepSpeed engines: each agent's adapter is loaded
        before training, then saved after. The base model stays unchanged.

        Args:
            adapter_state_dict: dict of adapter parameter tensors (CPU)
        """
        if adapter_state_dict is None:
            return

        model = self.actor.model.module
        if hasattr(model, 'peft_config'):
            from peft import set_peft_model_state_dict
            params = [p for p in model.parameters() if p.requires_grad]
            with deepspeed.zero.GatheredParameters(params, modifier_rank=0,
                    enabled=self.strategy.args.zero_stage == 3):
                from peft import get_peft_model_state_dict
                expected = get_peft_model_state_dict(model, save_embedding_layers=False)
                if expected.keys() != adapter_state_dict.keys():
                    raise ValueError("adapter keys do not match")
                set_peft_model_state_dict(model, adapter_state_dict)
                loaded = get_peft_model_state_dict(model, save_embedding_layers=False)
                if any(not torch.equal(v, adapter_state_dict[k].to(v)) for k,v in loaded.items()):
                    raise RuntimeError("adapter roundtrip mismatch")
        else:
            # No LoRA: replace full model weights (slow, for non-LoRA shared mode)
            self.load_state_dict(adapter_state_dict)

    def save_adapter(self):
        """Save the current LoRA adapter's weights.

        Returns:
            dict of adapter parameter tensors on CPU
        """
        model = self.actor.model.module
        if hasattr(model, 'peft_config'):
            from peft import get_peft_model_state_dict
            params = [p for p in model.parameters() if p.requires_grad]
            with deepspeed.zero.GatheredParameters(params, enabled=self.strategy.args.zero_stage == 3):
                state = get_peft_model_state_dict(model, save_embedding_layers=False)
                if not state or any(v.numel()==0 for v in state.values()):
                    raise RuntimeError("empty adapter")
                return {k: v.detach().cpu().clone() for k,v in state.items()}
        else:
            # No LoRA: save full model weights
            return self.get_state_dict()

    def unload_adapter(self):
        """Reset adapter weights to initialization (for clean swap to next agent).

        lora_A → Kaiming uniform (original init)
        lora_B → zeros (original init, so adapter output is zero)
        """
        model = self.actor.model.module
        if not hasattr(model, 'peft_config'):
            return

        for name, param in model.named_parameters():
            if 'lora_A' in name:
                with deepspeed.zero.GatheredParameters(
                    [param], enabled=self.args.zero_stage == 3
                ):
                    torch.nn.init.kaiming_uniform_(param.data, a=math.sqrt(5))
            elif 'lora_B' in name:
                with deepspeed.zero.GatheredParameters(
                    [param], enabled=self.args.zero_stage == 3
                ):
                    param.data.zero_()

    def broadcast_to_vllm(self):
        """Remote-callable method to sync model weights to vLLM engines.

        Used by the controller for shared engine setups where weight sync
        needs to be triggered between agent generations.
        """
        if hasattr(self, 'trainer') and self.trainer is not None:
            self.trainer._broadcast_to_vllm()
        else:
            self._broadcast_to_vllm()

    def sft_on_trajectories(self, trajectories, epochs=1, lr=1e-5, batch_size=4,
                           loss_scale=1.0, sft_weight=1.0):
        """
        Fine-tune on best trajectories for evolution SFT.

        Args:
            trajectories: list of {"sequences", "attention_mask", "action_mask", "reward"}
            epochs: number of SFT epochs
            lr: learning rate for SFT
            batch_size: number of trajectories per batch
            loss_scale: scale factor for SFT loss
            sft_weight: weight of SFT relative to RL (for logging)

        Returns:
            status dict with SFT metrics
        """
        if not trajectories:
            return {"status": "no_trajectories"}

        from marti.optimizer_slots import sft_shard
        engine = self.actor.model
        zero = engine.optimizer
        optimizer = zero.optimizer
        rank = torch.distributed.get_rank()
        workers = torch.distributed.get_world_size()
        gas = engine.gradient_accumulation_steps()
        if engine.micro_steps % gas:
            raise RuntimeError("SFT cannot start with pending gradients")
        self.actor.train()
        device = torch.cuda.current_device()
        old_scheduler = engine.lr_scheduler
        old_lrs = [g["lr"] for g in optimizer.param_groups]
        before = engine.micro_steps
        total = torch.zeros((),device=device)
        steps = 0
        try:
            engine.lr_scheduler = None
            optimizer.state.clear()
            zero.refresh_fp32_params()
            for g in optimizer.param_groups:
                g["lr"] = lr
            for _ in range(epochs):
                for start in range(0,len(trajectories),batch_size):
                    batch = trajectories[start:start+batch_size]
                    local = list(sft_shard(len(batch),rank,workers))
                    for pos,(idx,scale) in enumerate(local):
                        engine.set_gradient_accumulation_boundary(pos == len(local)-1)
                        row = batch[idx]
                        ids = row["sequences"][None].to(device)
                        mask = row["attention_mask"][None].to(device)
                        targets = row["action_mask"][None].to(device).bool() & mask.bool()
                        if not targets[:,1:].any():
                            raise ValueError("empty supervised response")
                        end = int(mask[0].nonzero()[-1].item()) + 1
                        start = int(targets[0].nonzero()[0].item())
                        if start < 1 or not targets[0,start:end].all():
                            raise ValueError("expected a contiguous SFT completion")
                        logp = self.actor(ids[:,:end], num_actions=end-start, attention_mask=mask[:,:end])
                        loss = -logp.float().mean()
                        if not torch.isfinite(loss):
                            raise RuntimeError("nonfinite SFT loss")
                        total += loss.detach()*scale
                        engine.backward(loss * (scale*loss_scale*sft_weight*gas))
                        del logp,loss
                    previous = engine.global_steps
                    engine.step()
                    if engine.global_steps != previous+1 or getattr(zero,"overflow",False):
                        raise RuntimeError("SFT update did not complete")
                    steps += 1
            torch.distributed.all_reduce(total)
            return {"sft_loss":total.item()/(workers*steps),"num_steps":steps}
        finally:
            engine.set_gradient_accumulation_boundary(None)
            engine.micro_steps = before
            engine.lr_scheduler = old_scheduler
            for group, old_lr in zip(optimizer.param_groups,old_lrs):
                group["lr"] = old_lr
            optimizer.state.clear()
