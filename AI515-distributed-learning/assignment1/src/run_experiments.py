# Generated from the supplementary notebook; algorithm cells are unchanged.
import os
os.environ.setdefault("MPLBACKEND", "Agg")
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--benchmark", action="store_true")
parser.add_argument("--case-file")
parser.add_argument("--case-root")
parser.add_argument("--gpus", type=int, nargs="+")
parser.add_argument("--output-root", default="results")
parser.add_argument("--data-root", default="data")
parser.add_argument("--seeds", type=int, nargs="+")
parser.add_argument("--threads", type=int, default=4)
args = parser.parse_args()
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, Subset, DataLoader
from torchvision import datasets, transforms
from collections import defaultdict
from typing import List, Dict
import matplotlib.pyplot as plt

#! Keep diagnostics in files as well as notebook outputs.
import csv
import hashlib
import json
import math
import platform
import shutil
import sys
import time
import traceback
import uuid
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

EXPERIMENT_RUNS = {}


class _LogStream:
    def __init__(self, console, logfile):
        self.console = console
        self.logfile = logfile

    def write(self, text):
        self.console.write(text)
        self.logfile.write(text)
        self.logfile.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.logfile.flush()

    def __getattr__(self, name):
        return getattr(self.console, name)


class ExperimentLog:
    def __init__(self, config, directory='assignment1_logs'):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        setting = 'IID' if config['iid'] else 'NonIID'
        self.run_id = f"{config['method']}_{setting}_{stamp}_{uuid.uuid4().hex[:8]}"
        self.prefix = self.directory / self.run_id
        self.started = time.perf_counter()
        self.summary = {
            'run_id': self.run_id, 'status': 'running', 'config': config,
            'runtime': {
                'python': platform.python_version(), 'torch': str(torch.__version__),
                'numpy': np.__version__, 'cuda': torch.version.cuda,
                'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
                'torch_initial_seed': torch.initial_seed(),
            },
            'rounds': [],
        }

    def __enter__(self):
        self.stack = ExitStack()
        self.console_file = self.stack.enter_context(self.prefix.with_suffix('.txt').open('w', encoding='utf-8'))
        self.events_file = self.stack.enter_context(self.prefix.with_suffix('.jsonl').open('w', encoding='utf-8'))
        self.metrics_file = self.stack.enter_context(self.prefix.with_suffix('.csv').open('w', newline='', encoding='utf-8'))
        self.metrics = csv.DictWriter(self.metrics_file, fieldnames=[
            'round', 'selected_users', 'avg_local_loss', 'global_loss',
            'accuracy', 'seconds', 'train_seconds', 'aggregation_seconds', 'evaluation_seconds',
            'samples_processed', 'local_optimizer_steps', 'gradient_evaluations',
            'training_samples_per_second', 'estimated_upload_bytes', 'estimated_download_bytes',
            'estimated_payload_bytes', 'gpu_peak_memory_mb',
        ])
        self.metrics.writeheader()
        self.metrics_file.flush()
        #! Keep the notebook output and a flushed text copy of stdout/stderr.
        self.stack.enter_context(redirect_stdout(_LogStream(sys.stdout, self.console_file)))
        self.stack.enter_context(redirect_stderr(_LogStream(sys.stderr, self.console_file)))
        self.event('run_start', config=self.summary['config'], runtime=self.summary['runtime'])
        self.save_summary()
        EXPERIMENT_RUNS[(self.summary['config']['method'], self.summary['config']['iid'])] = str(self.prefix.with_suffix('.json'))
        print(f"Run: {self.run_id}\nConfig: {json.dumps(self.summary['config'])}", flush=True)
        print(f"Runtime: {json.dumps(self.summary['runtime'])}\nLogs: {self.directory}", flush=True)
        return self

    def event(self, event, **details):
        record = {
            'time_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'event': event, **details,
        }
        self.events_file.write(json.dumps(record, ensure_ascii=False) + '\n')
        self.events_file.flush()

    def save_summary(self):
        self.prefix.with_suffix('.json').write_text(
            json.dumps(self.summary, ensure_ascii=False, indent=2), encoding='utf-8'
        )

    def record_round(self, **metrics):
        self.summary['rounds'].append(metrics)
        self.metrics.writerow({**metrics, 'selected_users': json.dumps(metrics['selected_users'])})
        self.metrics_file.flush()
        self.event('round_end', **metrics)
        self.save_summary()

    def __exit__(self, error_type, error, tb):
        if error_type is None:
            self.summary['status'] = 'completed'
        else:
            self.summary['status'] = 'interrupted' if issubclass(error_type, KeyboardInterrupt) else 'failed'
            detail = ''.join(traceback.format_exception(error_type, error, tb))
            self.summary['error'] = {'type': error_type.__name__, 'message': str(error), 'traceback': detail}
            self.event('run_error', **self.summary['error'])
            print(detail, file=sys.stderr, end='', flush=True)
        self.summary['seconds'] = time.perf_counter() - self.started
        self.save_summary()
        #! Export completed/partial observations before packaging the logs; plot errors must not hide training errors.
        exporter = globals().get('export_report_artifacts')
        if exporter is not None:
            try:
                report_dir = exporter(EXPERIMENT_RUNS, self.directory / 'report', show=False)
                self.summary['report_directory'] = str(report_dir)
                self.event('report_export', directory=str(report_dir))
            except Exception as report_error:
                detail = traceback.format_exc()
                self.summary['report_error'] = {'message': str(report_error), 'traceback': detail}
                self.event('report_export_error', message=str(report_error), traceback=detail)
                print(f'Report export failed:\n{detail}', file=sys.stderr, flush=True)
        self.event('run_end', status=self.summary['status'], seconds=self.summary['seconds'])
        self.save_summary()
        print(f"Run {self.summary['status']}. Saved {len(self.summary['rounds'])} completed rounds.", flush=True)
        self.stack.close()
        archive = shutil.make_archive(str(self.directory.parent / self.directory.name), 'zip', self.directory)
        print(f'Log archive: {archive}', flush=True)
        return False

# import additional libraries here if necessary.

device = 'cuda' if torch.cuda.is_available() else 'cpu'

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    #random.seed(seed)
seed_everything(42)

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.fc1 = nn.Linear(64 * 8 * 8, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = torch.relu(self.conv1(x))
        x = torch.max_pool2d(x, 2)
        x = torch.relu(self.conv2(x))
        x = torch.max_pool2d(x, 2)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)

        return x

torch.set_num_threads(args.threads)
def split_data_iid(dataset: Dataset, num_users: int) -> List[Subset]:
    num_items = len(dataset) // num_users
    indices = np.random.permutation(len(dataset))
    return [Subset(dataset, indices[i * num_items:(i + 1) * num_items]) for i in range(num_users)]

def split_data_non_iid(dataset: Dataset, num_users: int, alpha: float) -> List[Subset]:
    num_classes = len(dataset.classes)
    class_indices = defaultdict(list)

    for idx, (_, label) in enumerate(dataset):
        class_indices[label].append(idx)

    class_indices = {k: np.array(v) for k, v in class_indices.items()}
    dirichlet_dist = np.random.dirichlet(np.repeat(alpha, num_users), num_classes)

    user_indices = [[] for _ in range(num_users)]
    for class_id, probabilities in enumerate(dirichlet_dist):
        class_idx = class_indices[class_id]
        np.random.shuffle(class_idx)
        split_points = (np.cumsum(probabilities)[:-1] * len(class_idx)).astype(int)
        split = np.split(class_idx, split_points)

        for user_id, data in enumerate(split):
          user_indices[user_id].extend(data.tolist())

    # Create Subsets for each user
    return [Subset(dataset, indices) for indices in user_indices]

transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
cifar10_train = datasets.CIFAR10(root=args.data_root, train=True, download=True, transform=transform)
cifar10_test = datasets.CIFAR10(root=args.data_root, train=False, download=True, transform=transform)

test_loader = DataLoader(cifar10_test, batch_size=128, shuffle=False)

class SAM:
    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        self.rho = rho
        self.base_optimizer = base_optimizer(params, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.perturbations = {}

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        # TODO:
        # 1. Compute the global L2 norm of gradients.
        # 2. Calculate the perturbation for each parameter.
        # 3. Perturb model parameters.
        # ============================ Implement Here ============================
        #! Normalize by the gradient norm of the whole model, not each layer.
        grad_norms = [
            param.grad.norm(p=2)
            for group in self.param_groups
            for param in group['params']
            if param.grad is not None
        ]
        if grad_norms:
            grad_norm = torch.stack(grad_norms).norm(p=2)
            scale = self.rho / (grad_norm + 1e-12)
            for group in self.param_groups:
                for param in group['params']:
                    if param.grad is None:
                        continue
                    perturbation = param.grad * scale
                    self.perturbations[param] = perturbation
                    param.add_(perturbation)
        if zero_grad:
            self.zero_grad()
        # ========================================================================

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        # TODO:
        # 1. Restore the original model parameters.
        # 2. Update the model using the base optimizer.
        # ============================ Implement Here ============================
        #! Restore all perturbed parameters, even if a second gradient is absent.
        for param, perturbation in self.perturbations.items():
            param.sub_(perturbation)
        self.perturbations.clear()
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()
        # ========================================================================

    def zero_grad(self):
        self.base_optimizer.zero_grad()

class User:
    def __init__(self, user_id, model, data, lr, method, rho):
        self.user_id = user_id
        self.model = model
        self.data = data
        self.lr = lr
        self.method = method
        self.rho = rho
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        # You can use this variable to implement SCAFFOLD.
        self.c_local = {name: torch.zeros_like(param) for name, param in self.model.named_parameters()}

    def train(self, global_model: nn.Module, epochs: int, global_control: Dict[str, torch.Tensor] = None,
              run_log=None, round_num=None):
        self.model.load_state_dict(global_model.state_dict())
        self.model.train()
        global_params = {name: param.detach().clone() for name, param in global_model.named_parameters()}
        criterion = nn.CrossEntropyLoss()
        if self.method == 'FedSAM':
            optimizer = SAM(
                self.model.parameters(),
                base_optimizer=optim.SGD,
                lr=self.lr,
                rho=self.rho
            )
        else:
            optimizer = optim.SGD(self.model.parameters(), lr=self.lr)

        train_loader = DataLoader(self.data, batch_size=32, shuffle=True)
        total_loss = 0.0
        local_steps = 0

        # You can use this variable to implement SCAFFOLD.
        delta_c_local = {name: torch.zeros_like(param) for name, param in self.c_local.items()}

        #! Keep the last local position in the error log without changing the update rule.
        self._training_progress = {'epoch': 0, 'batch': 0, 'local_steps': 0}
        for epoch in range(epochs):
            epoch_started = time.perf_counter()
            epoch_loss = 0.0
            epoch_steps = 0
            for batch_num, (images, labels) in enumerate(train_loader, start=1):
                self._training_progress.update(epoch=epoch + 1, batch=batch_num, local_steps=local_steps)
                images, labels = images.to(self.device), labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)

                if self.method == 'FedSAM':
                  # TODO: Implement SAM optimization step
                  # ============================ Implement Here ============================
                  #! Use the gradient at w + epsilon to update the original w.
                  loss.backward()
                  optimizer.first_step(zero_grad=True)
                  perturbed_loss = criterion(self.model(images), labels)
                  perturbed_loss.backward()
                  optimizer.second_step(zero_grad=True)
                  # ========================================================================

                else:
                    loss.backward()

                    if self.method == 'SCAFFOLD':
                      # TODO:
                      # ============================ Implement Here ============================
                      #! Correct client drift with g_i - c_i + c (Lec08, p.8).
                      with torch.no_grad():
                          for name, param in self.model.named_parameters():
                              if param.grad is not None:
                                  param.grad.add_(global_control[name] - self.c_local[name])
                      # ========================================================================

                    optimizer.step()
                batch_loss = loss.item()
                total_loss += batch_loss
                epoch_loss += batch_loss
                local_steps += 1
                epoch_steps += 1
                self._training_progress['local_steps'] = local_steps
            epoch_seconds = time.perf_counter() - epoch_started
            epoch_avg_loss = epoch_loss / epoch_steps
            print(
                f"  User {self.user_id} epoch {epoch + 1}/{epochs}: "
                f"loss={epoch_avg_loss:.6f}, batches={epoch_steps}, time={epoch_seconds:.1f}s",
                flush=True,
            )
            if run_log is not None:
                run_log.event(
                    'local_epoch', round=round_num, user=self.user_id, epoch=epoch + 1,
                    loss=epoch_avg_loss, batches=epoch_steps, seconds=epoch_seconds,
                )


        if self.method == 'SCAFFOLD':
            # TODO: Update delta_c_local for SCAFFOLD
            # ============================ Implement Here ============================
            #! Option II: K counts minibatch updates, not local epochs (Lec08, p.9).
            with torch.no_grad():
                for name, param in self.model.named_parameters():
                    new_control = (
                        self.c_local[name] - global_control[name]
                        + (global_params[name] - param) / (local_steps * self.lr)
                    )
                    delta_c_local[name] = new_control - self.c_local[name]
                    self.c_local[name] = new_control
            # ========================================================================

        avg_loss = total_loss / local_steps

        local_update = {
            name: param.detach().clone()
            for name, param in self.model.state_dict().items()
        }

        #! Release idle gradients consistently across all three methods.
        self.model.zero_grad(set_to_none=True)
        return local_update, delta_c_local, avg_loss


# Define the Server class
class Server:
    def __init__(self, model: nn.Module, users: List[User], method: str):
        self.global_model = model
        self.users = users
        self.method = method
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.global_model.to(self.device)
        # SCAFFOLD c_global
        self.c_global = {name: torch.zeros_like(param) for name, param in self.global_model.named_parameters()}


    def select_users(self, fraction: float):
        num_selected = max(1, int(fraction * len(self.users)))
        return np.random.choice(self.users, num_selected, replace=False)

    def aggregate(self, updates: List[Dict[str, torch.Tensor]], sample_counts: List[int], delta_cs: List[Dict[str, torch.Tensor]] = None):

        avg_update = {name: torch.zeros_like(param) for name, param in updates[0].items()}
        total_samples = sum(sample_counts)

        # TODO: Aggregate the local updates
        # ============================ Implement Here ============================
        #! SCAFFOLD uses a client mean; FedAvg/FedSAM use sample weights.
        for update, num_samples in zip(updates, sample_counts):
            if self.method == 'SCAFFOLD':
                weight = 1.0 / len(updates)
            else:
                weight = num_samples / total_samples
            for name in avg_update:
                avg_update[name].add_(update[name], alpha=weight)
        # ========================================================================

        self.global_model.load_state_dict(avg_update)

        if self.method == 'SCAFFOLD':
            # TODO: Update c_global for SCAFFOLD
            # ============================ Implement Here ============================
            #! Only selected clients change c_i; divide their changes by all N clients.
            for delta_c in delta_cs:
                for name in self.c_global:
                    self.c_global[name].add_(delta_c[name], alpha=1.0 / len(self.users))
            # ========================================================================


    def evaluate(self, test_loader: DataLoader):
        self.global_model.eval()
        correct, total = 0, 0
        criterion = nn.CrossEntropyLoss()
        total_loss = 0.0

        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.global_model(images)
                loss = criterion(outputs, labels)
                total_loss += loss.item()

                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        avg_loss = total_loss / len(test_loader)
        return accuracy, avg_loss


def federated_learning(
    server: Server, rounds: int, epochs: int, fraction: float, test_loader: DataLoader,
    run_log=None,
):
    accuracy_history = []
    model_bytes = sum(value.numel() * value.element_size() for value in server.global_model.state_dict().values())
    control_bytes = sum(value.numel() * value.element_size() for value in server.c_global.values()) if server.method == 'SCAFFOLD' else 0
    for round_num in range(rounds):
        if torch.cuda.is_available():
            torch.cuda.synchronize(server.device)
        round_started = time.perf_counter()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(server.device)
        print(f"Round {round_num + 1}/{rounds} starting...", flush=True)
        selected_users = server.select_users(fraction)
        selected_ids = [user.user_id for user in selected_users]
        if run_log is not None:
            run_log.event('round_start', round=round_num + 1, selected_users=selected_ids)
        updates = []
        delta_cs = []  # For SCAFFOLD
        sample_counts = []
        local_losses = []
        optimizer_steps = 0
        training_started = time.perf_counter()

        #! Preserve client context before training so a failure identifies the user and batch.
        for user in selected_users:
            started = time.perf_counter()
            user._training_progress = {'epoch': 0, 'batch': 0, 'local_steps': 0}
            print(f" User {user.user_id} starting ({len(user.data)} samples).", flush=True)
            if run_log is not None:
                run_log.event('client_start', round=round_num + 1, user=user.user_id, samples=len(user.data))
            try:
                if server.method == 'SCAFFOLD':
                    local_update, delta_c, local_loss = user.train(
                        server.global_model, epochs, server.c_global, run_log=run_log, round_num=round_num + 1
                    )
                    delta_cs.append(delta_c)
                else:
                    local_update, _, local_loss = user.train(
                        server.global_model, epochs, run_log=run_log, round_num=round_num + 1
                    )
                if not math.isfinite(local_loss):
                    raise FloatingPointError(f'User {user.user_id}: non-finite local loss {local_loss}')
                for name, value in local_update.items():
                    if not torch.isfinite(value).all().item():
                        raise FloatingPointError(f'User {user.user_id}: non-finite parameter {name}')
            except BaseException as error:
                progress = getattr(user, '_training_progress', {})
                print(f" User {user.user_id} failed: {type(error).__name__}: {error}; progress={progress}", flush=True)
                if run_log is not None:
                    run_log.event(
                        'client_error', round=round_num + 1, user=user.user_id,
                        progress=progress, error_type=type(error).__name__, message=str(error),
                    )
                raise
            elapsed = time.perf_counter() - started
            progress = getattr(user, '_training_progress', {})
            optimizer_steps += progress.get('local_steps', 0)
            print(f" User {user.user_id} completed: loss={local_loss:.6f}, {elapsed:.1f}s.", flush=True)
            if run_log is not None:
                run_log.event(
                    'client_end', round=round_num + 1, user=user.user_id,
                    loss=local_loss, seconds=elapsed, progress=progress, samples=len(user.data),
                    optimizer_steps=progress.get('local_steps', 0),
                    gradient_evaluations=progress.get('local_steps', 0) * (2 if server.method == 'FedSAM' else 1),
                )
            updates.append(local_update)
            sample_counts.append(len(user.data))
            local_losses.append(local_loss)

        if torch.cuda.is_available():
            torch.cuda.synchronize(server.device)
        train_seconds = time.perf_counter() - training_started
        avg_local_loss = sum(local_losses) / len(local_losses)
        if run_log is not None:
            run_log.event('aggregation_start', round=round_num + 1)
        aggregation_started = time.perf_counter()
        if server.method == 'SCAFFOLD':
            server.aggregate(updates, sample_counts, delta_cs)
        else:
            server.aggregate(updates, sample_counts)
        if torch.cuda.is_available():
            torch.cuda.synchronize(server.device)
        aggregation_seconds = time.perf_counter() - aggregation_started
        if run_log is not None:
            run_log.event('evaluation_start', round=round_num + 1)
        evaluation_started = time.perf_counter()
        accuracy, global_loss = server.evaluate(test_loader)
        if torch.cuda.is_available():
            torch.cuda.synchronize(server.device)
        evaluation_seconds = time.perf_counter() - evaluation_started
        if not math.isfinite(global_loss):
            raise FloatingPointError(f'Round {round_num + 1}: non-finite global loss {global_loss}')
        seconds = time.perf_counter() - round_started
        print(f"Round {round_num + 1}/{rounds} completed.", flush=True)
        print(f" Avg Local Loss: {avg_local_loss:.4f}", flush=True)
        print(f" Global Loss: {global_loss:.4f}, Accuracy: {accuracy:.2f}%, Time: {seconds:.1f}s", flush=True)
        accuracy_history.append(accuracy)
        if run_log is not None:
            #! Payload counts tensor bytes for unicast upload/download, not actual network traffic.
            payload_one_way = len(selected_users) * (model_bytes + control_bytes)
            samples_processed = sum(sample_counts) * epochs
            run_log.record_round(
                round=round_num + 1, selected_users=selected_ids,
                avg_local_loss=avg_local_loss, global_loss=global_loss,
                accuracy=accuracy, seconds=seconds,
                train_seconds=train_seconds, aggregation_seconds=aggregation_seconds,
                evaluation_seconds=evaluation_seconds, samples_processed=samples_processed,
                local_optimizer_steps=optimizer_steps,
                gradient_evaluations=optimizer_steps * (2 if server.method == 'FedSAM' else 1),
                training_samples_per_second=samples_processed / train_seconds if train_seconds else None,
                estimated_upload_bytes=payload_one_way, estimated_download_bytes=payload_one_way,
                estimated_payload_bytes=2 * payload_one_way,
                gpu_peak_memory_mb=(torch.cuda.max_memory_allocated(server.device) / 2**20
                                    if torch.cuda.is_available() else None),
            )
    return accuracy_history


def federated_learning_with_scenario(
    server_class,
    user_class,
    global_model_class,
    dataset: Dataset,
    num_users: int,
    rounds: int,
    epochs: int,
    fraction: float,
    iid: bool,
    lr: float,
    alpha: float,
    test_loader: DataLoader,
    method: str,
    rho: float,
    log_dir: str = 'assignment1_logs',
):
    #! Each execution gets its own files; completed rounds are flushed before the next round.
    config = {
        'method': method, 'iid': iid, 'num_users': num_users, 'rounds': rounds,
        'epochs': epochs, 'fraction': fraction, 'lr': lr, 'alpha': alpha, 'rho': rho,
        'train_samples': len(dataset), 'test_samples': len(test_loader.dataset),
        'train_batch_size': 32, 'test_batch_size': test_loader.batch_size,
        'class_names': list(dataset.classes) if hasattr(dataset, 'classes') else None,
    }
    with ExperimentLog(config, log_dir) as run_log:
        if iid:
            user_data = split_data_iid(dataset, num_users)
            print(f"Data split: IID with {num_users} users.", flush=True)
        else:
            user_data = split_data_non_iid(dataset, num_users, alpha)
            print(f"Data split: Non-IID with {num_users} users (alpha={alpha}).", flush=True)

        partition = [
            {'user': i, 'samples': len(data),
             'indices_sha256': hashlib.sha256(np.asarray(data.indices, dtype=np.int64).tobytes()).hexdigest()}
            for i, data in enumerate(user_data)
        ]
        if hasattr(dataset, 'targets') and hasattr(dataset, 'classes'):
            targets = np.asarray(dataset.targets)
            for item, data in zip(partition, user_data):
                labels = targets[np.asarray(data.indices, dtype=int)]
                item['label_counts'] = np.bincount(labels, minlength=len(dataset.classes)).tolist()
        run_log.summary['partition'] = partition
        run_log.event('data_partition', users=partition)
        run_log.save_summary()

        users = [
            user_class(user_id=i, model=global_model_class(), data=user_data[i], lr=lr, method=method, rho=rho)
            for i in range(num_users)
        ]
        global_model = global_model_class()
        server = server_class(model=global_model, users=users, method=method)
        initial_hash = hashlib.sha256()
        for name, value in server.global_model.state_dict().items():
            initial_hash.update(name.encode('utf-8'))
            initial_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
        run_log.summary['model'] = {
            'name': global_model_class.__name__,
            'parameters': sum(param.numel() for param in server.global_model.parameters()),
            'model_tensor_bytes': sum(value.numel() * value.element_size() for value in server.global_model.state_dict().values()),
            'control_tensor_bytes': sum(value.numel() * value.element_size() for value in server.c_global.values()) if method == 'SCAFFOLD' else 0,
            'initial_sha256': initial_hash.hexdigest(),
        }
        run_log.save_summary()
        accuracy_history = federated_learning(server, rounds, epochs, fraction, test_loader, run_log=run_log)
        return accuracy_history

import copy
import gc
import itertools
import random
import types
import zipfile
try:
    from IPython.display import display
except ImportError:
    def display(value):
        print(value)

SUITE_VERSION = "validation-grid-v2"


def implementation_hash(model_class):
    def signature(code):
        return {
            "bytecode": code.co_code.hex(), "names": code.co_names, "variables": code.co_varnames,
            "constants": [signature(c) if isinstance(c, types.CodeType) else repr(c) for c in code.co_consts],
        }
    functions = [
        SAM.first_step, SAM.second_step, User.__init__, User.train, Server.__init__,
        Server.aggregate, UniformFedAvgServer.aggregate, paired_partition, validation_indices,
        evaluate_exact, update_diagnostics, control_error, execute_case, run_experiment_suite,
        model_class.__init__, model_class.forward,
    ]
    return hashlib.sha256(json.dumps([signature(f.__code__) for f in functions], sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sync_device():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def model_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validation_indices(dataset, fraction, seed):
    #! The official test set is never used to choose a hyperparameter.
    rng = np.random.RandomState(seed)
    targets = np.asarray(dataset.targets)
    training, validation = [], []
    for label in range(len(dataset.classes)):
        indices = rng.permutation(np.flatnonzero(targets == label))
        count = max(1, int(len(indices) * fraction))
        if count >= len(indices):
            raise ValueError("Each class needs both training and validation examples.")
        validation.extend(indices[:count].tolist())
        training.extend(indices[count:].tolist())
    return np.array(sorted(training)), np.array(sorted(validation))


def paired_partition(dataset, indices, num_users, iid, alpha, seed):
    #! Draw a client-allocation vector per class, as in the assignment template.
    rng = np.random.RandomState(seed)
    if iid:
        if len(indices) % num_users:
            raise ValueError("IID sample count must be divisible by the client count.")
        pieces = np.split(rng.permutation(indices), num_users)
    else:
        targets = np.asarray(dataset.targets)
        proportions = rng.dirichlet(np.repeat(alpha, num_users), len(dataset.classes))
        pieces = [[] for _ in range(num_users)]
        for label, probabilities in enumerate(proportions):
            class_indices = rng.permutation(indices[targets[indices] == label])
            cuts = (np.cumsum(probabilities)[:-1] * len(class_indices)).astype(int)
            for user_id, part in enumerate(np.split(class_indices, cuts)):
                pieces[user_id].extend(part.tolist())
    if any(len(part) == 0 for part in pieces):
        raise ValueError("Empty client partition; choose a different partition seed or alpha.")
    return [Subset(dataset, np.asarray(part, dtype=np.int64)) for part in pieces]


def evaluate_exact(model, loader, num_classes):
    model.eval()
    total_loss, batch_loss, correct, count = 0.0, 0.0, 0, 0
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_sum = nn.functional.cross_entropy(logits, labels, reduction="sum").item()
            predicted = logits.argmax(dim=1)
            total_loss += loss_sum
            batch_loss += loss_sum / labels.numel()
            correct += (predicted == labels).sum().item()
            count += labels.numel()
            pairs = labels.detach().cpu() * num_classes + predicted.detach().cpu()
            confusion += torch.bincount(pairs, minlength=num_classes**2).reshape(num_classes, num_classes)
    if count == 0:
        raise ValueError("The evaluation set is empty.")
    return {
        "accuracy": 100.0 * correct / count,
        "sample_mean_loss": total_loss / count,
        "template_batch_mean_loss": batch_loss / len(loader),
        "confusion": confusion.tolist(),
    }


class UniformFedAvgServer(Server):
    def aggregate(self, updates, sample_counts, delta_cs=None):
        #! This ablation changes only FedAvg's server aggregation weights.
        average = {name: torch.zeros_like(value) for name, value in updates[0].items()}
        for update in updates:
            for name in average:
                average[name].add_(update[name], alpha=1.0 / len(updates))
        self.global_model.load_state_dict(average)


def control_error(server):
    if server.method != "SCAFFOLD":
        return None
    error = 0.0
    for name, control in server.c_global.items():
        mean = torch.zeros_like(control)
        for user in server.users:
            mean.add_(user.c_local[name], alpha=1.0 / len(server.users))
        if not control.isfinite().all().item() or not mean.isfinite().all().item():
            raise FloatingPointError("Non-finite SCAFFOLD control variate.")
        error = max(error, (mean - control).abs().max().item())
    if error > 1e-4:
        raise FloatingPointError(f"SCAFFOLD control invariant failed: {error}")
    return error


def update_diagnostics(updates, before):
    mean = {name: torch.zeros_like(value) for name, value in before.items()}
    squared_norms = []
    for update in updates:
        squared_norms.append(sum((update[name] - before[name]).square().sum().item() for name in before))
        for name in mean:
            mean[name].add_(update[name] - before[name], alpha=1.0 / len(updates))
    mean_squared = sum(value.square().sum().item() for value in mean.values())
    return {
        "mean_client_update_l2": float(np.mean(np.sqrt(squared_norms))),
        "client_update_disagreement_l2": math.sqrt(max(0.0, float(np.mean(squared_norms)) - mean_squared)),
    }


def execute_case(root, config, dataset, train_indices, evaluation_loader, model_class=SimpleCNN):
    encoded = json.dumps(config, sort_keys=True).encode()
    case_id = config["label"] + "_" + hashlib.sha256(encoded).hexdigest()[:12]
    case_dir = root / "cases" / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    result_path = case_dir / "result.json"
    if result_path.exists():
        previous = json.loads(result_path.read_text())
        if previous["status"] == "completed" and previous["config"] == config:
            print(f"REUSE completed case: {case_id}", flush=True)
            return previous
    seed_everything(config["seed"])
    random.seed(config["seed"])
    subsets = paired_partition(
        dataset, train_indices, config["num_users"], config["iid"], config["alpha"], config["seed"]
    )
    #! Model initialization is independent of the partition and client constructors.
    seed_everything(config["seed"])
    initial = model_class()
    users = [
        User(i, copy.deepcopy(initial), subset, config["lr"], config["method"], config["rho"])
        for i, subset in enumerate(subsets)
    ]
    server_type = UniformFedAvgServer if config["aggregation"] == "uniform_fedavg" else Server
    server = server_type(copy.deepcopy(initial), users, config["method"])
    initial_sha256 = model_hash(server.global_model)
    selected_rng = np.random.RandomState(config["seed"] + 100_003)
    active = max(1, int(config["fraction"] * len(users)))
    schedule = [selected_rng.choice(len(users), active, replace=False).tolist() for _ in range(config["rounds"])]
    counts = [len(part) for part in subsets]
    np.savez_compressed(case_dir / "partition.npz", **{
        f"client_{i}": np.asarray(part.indices) for i, part in enumerate(subsets)
    })
    row_config = {
        **config, "train_samples": len(train_indices), "test_samples": len(evaluation_loader.dataset),
        "evaluation_split": config["stage"], "train_batch_size": 32,
        "test_batch_size": evaluation_loader.batch_size,
        "class_names": list(dataset.classes),
    }
    result = {
        "status": "running", "case_id": case_id, "config": config, "initial_sha256": initial_sha256,
        "sample_counts": counts, "schedule": schedule,
        "partition_sha256": hashlib.sha256(b"".join(
            np.asarray(part.indices, dtype=np.int64).tobytes() for part in subsets
        )).hexdigest(),
        "class_counts": [
            np.bincount(np.asarray(dataset.targets)[part.indices], minlength=len(dataset.classes)).tolist()
            for part in subsets
        ], "rounds": [],
    }
    atomic_json(result_path, result)
    started = time.perf_counter()
    try:
        with ExperimentLog(row_config, case_dir / "logs") as log:
            result["runtime"] = log.summary["runtime"]
            log.event("paired_protocol", initial_sha256=initial_sha256, schedule=schedule, sample_counts=counts)
            for round_id, selected in enumerate(schedule, start=1):
                sync_device()
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                tick = time.perf_counter()
                before = {name: value.detach().clone() for name, value in server.global_model.state_dict().items()}
                updates, deltas, losses = [], [], []
                training_started = time.perf_counter()
                for user_id in selected:
                    #! Every candidate receives identical minibatch RNG for a given round/client.
                    minibatch_seed = (config["seed"] * 1_000_003 + round_id * 1009 + user_id) % (2**32)
                    torch.manual_seed(minibatch_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(minibatch_seed)
                    user = users[user_id]
                    log.event("client_start", round=round_id, user=user_id, samples=len(user.data))
                    try:
                        update, delta, loss = user.train(
                            server.global_model, config["epochs"],
                            server.c_global if config["method"] == "SCAFFOLD" else None,
                            run_log=log, round_num=round_id,
                        )
                        if not math.isfinite(loss) or any(not value.isfinite().all().item() for value in update.values()):
                            raise FloatingPointError("Non-finite local loss or model.")
                    except BaseException as error:
                        log.event("client_error", round=round_id, user=user_id,
                                  progress=getattr(user, "_training_progress", {}),
                                  error_type=type(error).__name__, message=str(error))
                        raise
                    updates.append(update)
                    deltas.append(delta)
                    losses.append(loss)
                    log.event("client_end", round=round_id, user=user_id, loss=loss,
                              local_steps=user._training_progress["local_steps"])
                sync_device()
                training_seconds = time.perf_counter() - training_started
                aggregate_tick = time.perf_counter()
                server.aggregate(updates, [counts[i] for i in selected],
                                 deltas if config["method"] == "SCAFFOLD" else None)
                sync_device()
                aggregation_seconds = time.perf_counter() - aggregate_tick
                evaluate_tick = time.perf_counter()
                evaluated = evaluate_exact(server.global_model, evaluation_loader, len(dataset.classes))
                sync_device()
                evaluation_seconds = time.perf_counter() - evaluate_tick
                diagnostics = update_diagnostics(updates, before)
                diagnostics["control_invariant_max_abs"] = control_error(server)
                diagnostics["global_update_l2"] = math.sqrt(sum(
                    (value - before[name]).square().sum().item()
                    for name, value in server.global_model.state_dict().items()
                ))
                for name in ("accuracy", "sample_mean_loss", "template_batch_mean_loss"):
                    if not math.isfinite(evaluated[name]):
                        raise FloatingPointError(f"Non-finite evaluation: {name}")
                sync_device()
                seconds = time.perf_counter() - tick
                optimizer_steps = sum(math.ceil(counts[i] / 32) * config["epochs"] for i in selected)
                parameter_bytes = sum(value.numel() * value.element_size() for value in before.values())
                payload = 2 * active * parameter_bytes * (2 if config["method"] == "SCAFFOLD" else 1)
                peak = torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None
                row = {
                    "round": round_id, "selected_users": selected, **evaluated, **diagnostics,
                    "avg_local_loss": float(np.mean(losses)), "seconds": seconds,
                    "train_seconds": training_seconds, "aggregation_seconds": aggregation_seconds,
                    "evaluation_seconds": evaluation_seconds, "gpu_peak_memory_mb": peak,
                    "samples_processed": sum(counts[i] for i in selected) * config["epochs"],
                    "local_optimizer_steps": optimizer_steps,
                    "gradient_evaluations": optimizer_steps * (2 if config["method"] == "FedSAM" else 1),
                    "estimated_payload_bytes": payload,
                }
                result["rounds"].append(row)
                log.record_round(
                    round=round_id, selected_users=selected, avg_local_loss=row["avg_local_loss"],
                    global_loss=evaluated["template_batch_mean_loss"], accuracy=evaluated["accuracy"],
                    seconds=seconds, train_seconds=training_seconds, aggregation_seconds=aggregation_seconds,
                    evaluation_seconds=evaluation_seconds, samples_processed=row["samples_processed"],
                    local_optimizer_steps=optimizer_steps, gradient_evaluations=row["gradient_evaluations"],
                    training_samples_per_second=row["samples_processed"] / training_seconds,
                    estimated_upload_bytes=payload // 2, estimated_download_bytes=payload // 2,
                    estimated_payload_bytes=payload, gpu_peak_memory_mb=peak,
                )
                log.event("extended_round_metrics", **row)
                atomic_json(result_path, result)
                print(f"{config['label']} round {round_id}/{config['rounds']}: "
                      f"{config['stage']} accuracy={evaluated['accuracy']:.2f}%, "
                      f"sample CE={evaluated['sample_mean_loss']:.6f}, time={seconds:.2f}s", flush=True)
                del updates, deltas, before
        result["status"] = "completed"
        result["total_wall_seconds"] = time.perf_counter() - started
        if config["stage"] == "test":
            #! Only final-round weights are saved; test maxima never select a model.
            checkpoint = root / "models" / (case_id + ".pt")
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            state = {name: value.detach().cpu() for name, value in server.global_model.state_dict().items()}
            torch.save({"model": state, "config": config}, checkpoint)
            result["final_model"] = str(checkpoint)
    except BaseException as error:
        result["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        result["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        raise
    finally:
        atomic_json(result_path, result)
        del users, server, initial
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return result


def run_experiment_suite(settings, dataset, test_dataset, model_class=SimpleCNN):
    settings = copy.deepcopy(settings)
    if settings["pilot_rounds"] < 3 or settings["final_rounds"] < 3:
        raise ValueError("At least three rounds are required for the selection window.")
    if not 0 < settings["validation_fraction"] < 1:
        raise ValueError("validation_fraction must be between zero and one.")
    if not settings["learning_rates"] or not settings["sam_radii"] or not settings["final_seeds"]:
        raise ValueError("The candidate and seed lists must not be empty.")
    if any(v <= 0 for v in settings["learning_rates"]) or any(v < 0 for v in settings["sam_radii"]):
        raise ValueError("Learning rates must be positive and SAM radii nonnegative.")
    if settings["epochs"] < 1 or not 0 < settings["fraction"] <= 1 or settings["alpha"] <= 0:
        raise ValueError("Invalid local epoch, client fraction, or Dirichlet setting.")
    if len(set(settings["final_seeds"])) != len(settings["final_seeds"]):
        raise ValueError("Final seeds must be unique.")
    extra_epochs = settings.get("epoch_ablation_epochs", [])
    if any(not isinstance(value, int) or value < 1 or value == settings["epochs"] for value in extra_epochs):
        raise ValueError("Epoch ablations must use positive integers different from the primary epoch count.")
    if len(set(extra_epochs)) != len(extra_epochs):
        raise ValueError("Epoch-ablation values must be unique.")
    #! Changing training code or datasets invalidates previously completed cached cases.
    settings["implementation_sha256"] = implementation_hash(model_class)
    settings["dataset_sha256"] = hashlib.sha256(
        np.asarray(dataset.targets, dtype=np.int64).tobytes()
        + str((len(dataset), len(test_dataset), dataset.classes)).encode()
    ).hexdigest()
    settings["torch_version"] = str(torch.__version__)
    fingerprint = hashlib.sha256((SUITE_VERSION + json.dumps(settings, sort_keys=True)).encode()).hexdigest()[:12]
    root = Path(settings["output_root"]).resolve() / (SUITE_VERSION + "_" + fingerprint)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"version": SUITE_VERSION, "settings": settings, "status": "running",
                "tuning": [], "selected": {}, "final": [], "epoch_ablation": [], "root": str(root)}
    atomic_json(root / "manifest.json", manifest)
    training, validation = validation_indices(dataset, settings["validation_fraction"], settings["validation_seed"])
    np.savez_compressed(root / "validation_split.npz", training=training, validation=validation)
    validation_loader = DataLoader(Subset(dataset, validation), batch_size=128, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    common = {key: settings[key] for key in ["num_users", "fraction", "alpha", "epochs"]}
    common["suite_version"] = SUITE_VERSION
    common["validation_seed"] = settings["validation_seed"]
    common["validation_fraction"] = settings["validation_fraction"]
    common["implementation_sha256"] = settings["implementation_sha256"]
    common["dataset_sha256"] = settings["dataset_sha256"]
    common["torch_version"] = settings["torch_version"]
    def case(method, iid, lr, rho, seed, rounds, stage, aggregation="default"):
        return {
            **common, "method": method, "iid": iid, "lr": lr, "rho": rho, "seed": seed,
            "rounds": rounds, "stage": stage, "aggregation": aggregation,
            "label": method + ("_IID" if iid else "_NonIID") + ("_uniform" if aggregation != "default" else ""),
        }
    try:
        for method in ["FedAvg", "FedSAM", "SCAFFOLD"]:
            radii = settings["sam_radii"] if method == "FedSAM" else [0.0]
            candidates = []
            for lr, rho in itertools.product(settings["learning_rates"], radii):
                config = case(method, False, lr, rho, settings["tuning_seed"],
                              settings["pilot_rounds"], "validation")
                result = execute_case(root, config, dataset, training, validation_loader, model_class)
                rows = result["rounds"][-3:]
                candidates.append({
                    "method": method, "lr": lr, "rho": rho, "case_id": result["case_id"],
                    "last3_validation_accuracy": float(np.mean([row["accuracy"] for row in rows])),
                    "last_validation_loss": rows[-1]["sample_mean_loss"],
                    "result": result,
                })
                manifest["tuning"].append(candidates[-1])
                atomic_json(root / "manifest.json", manifest)
            #! Selection uses only validation accuracy; validation CE breaks exact ties.
            winner = min(candidates, key=lambda row: (-row["last3_validation_accuracy"], row["last_validation_loss"]))
            manifest["selected"][method] = {key: value for key, value in winner.items() if key != "result"}
            atomic_json(root / "manifest.json", manifest)
            print("SELECTED (validation only):", json.dumps(manifest["selected"][method]), flush=True)
        all_training = np.arange(len(dataset), dtype=np.int64)
        for seed in settings["final_seeds"]:
            final_cases = []
            for method, iid in [("FedAvg", True), ("FedAvg", False), ("FedSAM", False), ("SCAFFOLD", False)]:
                chosen = manifest["selected"][method]
                final_cases.append(case(method, iid, chosen["lr"], chosen["rho"], seed,
                                        settings["final_rounds"], "test"))
            if settings["uniform_ablation"]:
                #! Match SCAFFOLD's learning rate, partition, initialization and batches.
                chosen = manifest["selected"]["SCAFFOLD"]
                final_cases.append(case("FedAvg", False, chosen["lr"], 0.0, seed,
                                        settings["final_rounds"], "test", "uniform_fedavg"))
            for config in final_cases:
                result = execute_case(root, config, dataset, all_training, test_loader, model_class)
                manifest["final"].append(result)
                atomic_json(root / "manifest.json", manifest)
            for epochs in extra_epochs:
                for method in ["FedAvg", "FedSAM", "SCAFFOLD"]:
                    chosen = manifest["selected"][method]
                    config = case(method, False, chosen["lr"], chosen["rho"], seed,
                                  settings["final_rounds"], "test")
                    #! Hold each selected learning rate fixed to isolate the local-epoch change.
                    config["epochs"] = epochs
                    config["label"] += f"_E{epochs}"
                    result = execute_case(root, config, dataset, all_training, test_loader, model_class)
                    manifest["epoch_ablation"].append(result)
                    atomic_json(root / "manifest.json", manifest)
        manifest["status"] = "completed"
    except BaseException as error:
        manifest["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        manifest["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        raise
    finally:
        atomic_json(root / "manifest.json", manifest)
        try:
            export_suite(manifest, show=False)
        except Exception as error:
            manifest["export_error"] = {"message": str(error), "traceback": traceback.format_exc()}
            atomic_json(root / "manifest.json", manifest)
            print("Artifact export failed; per-case JSON/logs are preserved:", error, flush=True)
    return manifest


def write_rows(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_suite(manifest, show=True):
    root = Path(manifest["root"])
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    tuning_rows = [{key: value for key, value in row.items() if key != "result"} for row in manifest["tuning"]]
    write_rows(root / "tuning.csv", tuning_rows)
    summaries, rounds = [], []
    for result in manifest["final"]:
        config, history = result["config"], result["rounds"]
        accuracy = np.array([row["accuracy"] for row in history])
        summaries.append({
            "case": config["label"], "seed": config["seed"], "lr": config["lr"], "rho": config["rho"],
            "final_accuracy": accuracy[-1], "best_accuracy_descriptive_only": accuracy.max(),
            "final_sample_mean_loss": history[-1]["sample_mean_loss"],
            "final_template_batch_mean_loss": history[-1]["template_batch_mean_loss"],
            "curve_mean": float(np.mean((accuracy[1:] + accuracy[:-1]) / 2)),
            "last5_std_within_run": float(accuracy[-5:].std()),
            "mean_round_seconds": float(np.mean([row["seconds"] for row in history])),
            "initial_sha256": result["initial_sha256"], "partition_sha256": result["partition_sha256"],
        })
        for row in history:
            rounds.append({"case": config["label"], "seed": config["seed"], "lr": config["lr"],
                           "rho": config["rho"], **{k: v for k, v in row.items() if k not in ["confusion", "selected_users"]}})
    write_rows(root / "final_summary.csv", summaries)
    write_rows(root / "round_metrics.csv", rounds)
    grouped = []
    for label in sorted({row["case"] for row in summaries}):
        rows = [row for row in summaries if row["case"] == label]
        grouped.append({
            "case": label, "n_seeds": len(rows),
            "mean_final_accuracy": float(np.mean([row["final_accuracy"] for row in rows])),
            "std_final_accuracy_across_seeds": float(np.std([row["final_accuracy"] for row in rows], ddof=1)) if len(rows) > 1 else None,
        })
    write_rows(root / "across_seed_summary.csv", grouped)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    def save(fig, name):
        for extension in ["png", "pdf"]:
            fig.savefig(figures / f"{name}.{extension}", bbox_inches="tight", dpi=180)
        if show:
            display(fig)
        plt.close(fig)
    if tuning_rows:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
        for ax, method in zip(axes, ["FedAvg", "FedSAM", "SCAFFOLD"]):
            rows = [row for row in tuning_rows if row["method"] == method]
            ax.bar(range(len(rows)), [row["last3_validation_accuracy"] for row in rows])
            ax.set_xticks(range(len(rows)), [f"lr={row['lr']}\nrho={row['rho']}" for row in rows])
            ax.set(title=method, ylabel="Last-three-round validation accuracy (%)")
        save(fig, "validation_grid")
    for seed in manifest["settings"]["final_seeds"]:
        results = [row for row in manifest["final"] if row["config"]["seed"] == seed]
        if not results:
            continue
        for name, selected in [
            ("iid_comparison", [r for r in results if r["config"]["method"] == "FedAvg" and r["config"]["aggregation"] == "default"]),
            ("non_iid_comparison", [r for r in results if not r["config"]["iid"]]),
        ]:
            fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
            for result in selected:
                history, config = result["rounds"], result["config"]
                label = config["label"].replace("_", " ")
                x = [row["round"] for row in history]
                axes[0].plot(x, [row["accuracy"] for row in history], marker=".", label=label)
                axes[1].plot(x, [row["sample_mean_loss"] for row in history], marker=".", label=label)
                axes[2].plot(np.cumsum([row["seconds"] for row in history]) / 60,
                             [row["accuracy"] for row in history], marker=".", label=label)
            for ax, xlabel, ylabel in zip(axes, ["Round", "Round", "Cumulative round time (min)"],
                                         ["Test accuracy (%)", "Sample-weighted test CE", "Test accuracy (%)"]):
                ax.set(xlabel=xlabel, ylabel=ylabel)
                ax.grid(alpha=0.2)
                ax.legend(fontsize=7)
            save(fig, f"{name}_seed{seed}")
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
        for result in results:
            if result["config"]["iid"]:
                continue
            history, label = result["rounds"], result["config"]["label"].replace("_", " ")
            for ax, key in zip(axes, ["client_update_disagreement_l2", "gpu_peak_memory_mb", "avg_local_loss"]):
                if any(row[key] is not None for row in history):
                    ax.plot([row["round"] for row in history], [row[key] for row in history], label=label)
        for ax, title in zip(axes, ["Client-update disagreement (L2)", "Peak allocated GPU memory (MiB)", "Mean reported local loss"]):
            ax.set(xlabel="Round", title=title)
            ax.grid(alpha=0.2)
            handles, _ = ax.get_legend_handles_labels()
            if handles:
                ax.legend(fontsize=7)
        save(fig, f"diagnostics_seed{seed}")
        fig, ax = plt.subplots(figsize=(6, 3.5), constrained_layout=True)
        for result in results:
            history = result["rounds"]
            cm = np.array(history[-1]["confusion"])
            per_class = 100 * np.divide(cm.diagonal(), cm.sum(axis=1),
                                       out=np.full(len(cm), np.nan), where=cm.sum(axis=1) != 0)
            ax.plot(range(len(cm)), per_class, marker=".", label=result["config"]["label"])
        ax.set(xlabel="CIFAR-10 class index", ylabel="Final per-class accuracy (%)")
        ax.legend(fontsize=7)
        save(fig, f"per_class_seed{seed}")
    export_additional_evidence(manifest, root, save)
    bundle = root.parent / (root.name + "_logs.zip")
    #! Checkpoints stay outside the compact log bundle; results and figures are included.
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in root.rglob("*"):
            if path.is_file() and path.suffix not in [".pt", ".zip"] and ".tmp" not in path.name:
                archive.write(path, str(path.relative_to(root)))
    if show:
        print("Selected settings:", json.dumps(manifest["selected"], indent=2))
        print("Final summaries:", json.dumps(summaries, indent=2))
        print("SUITE_RESULT_JSON_START")
        print(json.dumps(manifest, allow_nan=False))
        print("SUITE_RESULT_JSON_END")
        print("Log archive:", bundle, flush=True)
        #! On a server, retrieve the saved ZIP through Remote SSH or SFTP.
        print("Results directory:", root.resolve(), flush=True)
    return bundle


def export_additional_evidence(manifest, root, save):
    methods = ["FedAvg", "FedSAM", "SCAFFOLD"]
    colors = {"FedAvg": "#2563a6", "FedSAM": "#d97706", "SCAFFOLD": "#218b51"}
    primary = [
        result for result in manifest["final"]
        if not result["config"]["iid"] and result["config"]["aggregation"] == "default"
    ]
    ablations = manifest.get("epoch_ablation", [])
    if not primary:
        return
    def endpoint_stats(results):
        accuracy = [result["rounds"][-1]["accuracy"] for result in results]
        return float(np.mean(accuracy)), float(np.std(accuracy, ddof=1)) if len(accuracy) > 1 else 0.0
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), constrained_layout=True)
    seed_rows = []
    for index, method in enumerate(methods):
        results = [r for r in primary if r["config"]["method"] == method]
        if not results:
            continue
        mean, sd = endpoint_stats(results)
        axes[0].bar(index, mean, yerr=sd if len(results) > 1 else None,
                    capsize=3, color=colors[method], alpha=0.65)
        offsets = np.linspace(-0.12, 0.12, len(results)) if len(results) > 1 else [0]
        axes[0].scatter(index + np.array(offsets), [r["rounds"][-1]["accuracy"] for r in results],
                        color=colors[method], s=16, zorder=3)
        seed_rows.append({"method": method, "n_seeds": len(results), "mean_final_accuracy": mean,
                          "std_across_seeds": sd if len(results) > 1 else None})
    axes[0].set_xticks(range(3), methods, rotation=20)
    axes[0].set(title="(a) Seed variation: mean and SD", ylabel="Final test accuracy (%)")
    for lr in manifest["settings"]["learning_rates"]:
        rows = sorted([row for row in manifest["tuning"] if row["method"] == "FedSAM" and row["lr"] == lr],
                      key=lambda row: row["rho"])
        if rows:
            axes[1].plot([row["rho"] for row in rows], [row["last3_validation_accuracy"] for row in rows],
                         marker="o", label=f"lr={lr}")
    axes[1].set(title="(b) SAM radius: validation only", xlabel="SAM radius (rho)",
                ylabel="Last-three-round validation accuracy (%)")
    axes[1].legend(fontsize=7)
    epoch_rows, ablation_rounds = [], []
    for method in methods:
        results = [r for r in primary + ablations if r["config"]["method"] == method]
        epoch_counts = sorted({r["config"]["epochs"] for r in results})
        means, deviations = [], []
        for epochs in epoch_counts:
            group = [r for r in results if r["config"]["epochs"] == epochs]
            mean, sd = endpoint_stats(group)
            means.append(mean)
            deviations.append(sd)
            for result in group:
                history, config = result["rounds"], result["config"]
                epoch_rows.append({
                    "method": method, "epochs": epochs, "seed": config["seed"], "lr": config["lr"],
                    "rho": config["rho"], "final_accuracy": history[-1]["accuracy"],
                    "final_sample_mean_loss": history[-1]["sample_mean_loss"],
                    "total_round_seconds": sum(row["seconds"] for row in history),
                    "total_optimizer_steps": sum(row["local_optimizer_steps"] for row in history),
                })
        axes[2].errorbar(epoch_counts, means, yerr=deviations, marker="o", capsize=3,
                         color=colors[method], label=method)
    for result in ablations:
        for row in result["rounds"]:
            ablation_rounds.append({
                "method": result["config"]["method"], "seed": result["config"]["seed"],
                "epochs": result["config"]["epochs"],
                **{key: value for key, value in row.items() if key not in ["confusion", "selected_users"]},
            })
    axes[2].set(title="(c) Local epochs: fixed selected lr", xlabel="Local epochs", ylabel="Final test accuracy (%)")
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(labelsize=8)
    save(fig, "additional_experiments")
    write_rows(root / "seed_evidence.csv", seed_rows)
    write_rows(root / "epoch_ablation_summary.csv", epoch_rows)
    write_rows(root / "epoch_ablation_round_metrics.csv", ablation_rounds)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    for method in methods:
        results = [r for r in primary if r["config"]["method"] == method]
        if not results:
            continue
        for ax, key in zip(axes, ["accuracy", "sample_mean_loss", "client_update_disagreement_l2"]):
            values = np.array([[row[key] for row in r["rounds"]] for r in results])
            x = np.array([row["round"] for row in results[0]["rounds"]])
            mean = values.mean(axis=0)
            ax.plot(x, mean, label=method, color=colors[method])
            if len(results) > 1:
                sd = values.std(axis=0, ddof=1)
                ax.fill_between(x, mean - sd, mean + sd, color=colors[method], alpha=0.15)
    for ax, title in zip(axes, ["Test accuracy: mean and SD", "Sample-mean test CE: mean and SD",
                               "Update disagreement: mean and SD"]):
        ax.set(xlabel="Round", title=title)
        ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    save(fig, "non_iid_across_seeds")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
    fedavg = [r for r in manifest["final"] if r["config"]["method"] == "FedAvg"
              and r["config"]["aggregation"] == "default"]
    for iid in [True, False]:
        group = [r for r in fedavg if r["config"]["iid"] == iid]
        if not group:
            continue
        for ax, key in zip(axes[:2], ["accuracy", "sample_mean_loss"]):
            values = np.array([[row[key] for row in r["rounds"]] for r in group])
            x = [row["round"] for row in group[0]["rounds"]]
            mean = values.mean(axis=0)
            plotted, = ax.plot(x, mean, label="IID" if iid else "Non-IID",
                              linestyle="--" if iid else "-")
            if len(group) > 1:
                sd = values.std(axis=0, ddof=1)
                ax.fill_between(x, mean - sd, mean + sd, color=plotted.get_color(), alpha=0.15)
    gaps, gap_rows = [], []
    for seed in manifest["settings"]["final_seeds"]:
        pair = {r["config"]["iid"]: r for r in fedavg if r["config"]["seed"] == seed}
        if True in pair and False in pair:
            gaps.append([a["accuracy"] - b["accuracy"]
                         for a, b in zip(pair[True]["rounds"], pair[False]["rounds"])])
            for a, b in zip(pair[True]["rounds"], pair[False]["rounds"]):
                gap_rows.append({"seed": seed, "round": a["round"],
                                 "iid_accuracy": a["accuracy"], "non_iid_accuracy": b["accuracy"],
                                 "iid_minus_non_iid_pp": a["accuracy"] - b["accuracy"]})
    if gaps:
        values = np.array(gaps)
        x = np.arange(1, values.shape[1] + 1)
        axes[2].plot(x, values.mean(axis=0), color="#6e4a96", label="IID minus Non-IID")
        if len(values) > 1:
            sd = values.std(axis=0, ddof=1)
            axes[2].fill_between(x, values.mean(axis=0) - sd, values.mean(axis=0) + sd,
                                 color="#6e4a96", alpha=0.15)
        axes[2].axhline(0, color="#999999", linewidth=0.7)
    for ax, title, ylabel in zip(
        axes, ["FedAvg accuracy: mean and SD", "FedAvg CE: mean and SD", "IID accuracy gap: mean and SD"],
        ["Accuracy (%)", "Sample-mean test CE", "Accuracy difference (pp)"],
    ):
        ax.set(xlabel="Round", title=title, ylabel=ylabel)
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=7)
        ax.grid(alpha=0.2)
    save(fig, "iid_across_seeds")
    write_rows(root / "iid_gap_by_seed.csv", gap_rows)

    if ablations:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
        for ax, method in zip(axes, methods):
            results = [r for r in primary + ablations if r["config"]["method"] == method]
            for epochs in sorted({r["config"]["epochs"] for r in results}):
                group = [r for r in results if r["config"]["epochs"] == epochs]
                values = np.array([[row["accuracy"] for row in r["rounds"]] for r in group])
                x = [row["round"] for row in group[0]["rounds"]]
                mean = values.mean(axis=0)
                plotted, = ax.plot(x, mean, label=f"E={epochs}")
                if len(group) > 1:
                    sd = values.std(axis=0, ddof=1)
                    ax.fill_between(x, mean - sd, mean + sd, color=plotted.get_color(), alpha=0.15)
            ax.set(title=method, xlabel="Round", ylabel="Test accuracy (%)")
            ax.legend(fontsize=7)
            ax.grid(alpha=0.2)
        save(fig, "local_epoch_curves")


SETTINGS = {'num_users': 20, 'fraction': 0.4, 'alpha': 0.5, 'epochs': 5, 'learning_rates': [0.1, 0.05], 'sam_radii': [0.025, 0.05, 0.1], 'pilot_rounds': 8, 'final_rounds': 20, 'validation_fraction': 0.1, 'validation_seed': 20265541, 'tuning_seed': 42, 'final_seeds': [42, 43, 44], 'uniform_ablation': True, 'epoch_ablation_epochs': [1], 'output_root': 'assignment1_followup'}

SETTINGS["output_root"] = args.output_root
if args.seeds:
    SETTINGS["final_seeds"] = args.seeds
if not torch.cuda.is_available():
    raise RuntimeError("CUDA-enabled PyTorch and a visible GPU are required.")
print("GPU:", torch.cuda.get_device_name(0), "Torch:", torch.__version__, flush=True)
print("Settings:", json.dumps(SETTINGS, indent=2), flush=True)
if args.case_file:
    config=json.loads(Path(args.case_file).read_text())
    if config["stage"]=="validation":
        training,validation=validation_indices(cifar10_train,SETTINGS["validation_fraction"],SETTINGS["validation_seed"])
        loader=DataLoader(Subset(cifar10_train,validation),batch_size=128,shuffle=False)
    else:
        training=np.arange(len(cifar10_train),dtype=np.int64)
        loader=DataLoader(cifar10_test,batch_size=128,shuffle=False)
    execute_case(Path(args.case_root),config,cifar10_train,training,loader)
elif args.benchmark:
    root = Path(args.output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    training, validation = validation_indices(cifar10_train, SETTINGS["validation_fraction"], SETTINGS["validation_seed"])
    loader = DataLoader(Subset(cifar10_train, validation), batch_size=128, shuffle=False)
    measurements = []
    for method in ["FedAvg", "FedSAM", "SCAFFOLD"]:
        config = {key: SETTINGS[key] for key in ["num_users", "fraction", "alpha", "epochs"]}
        config.update(method=method, iid=False, lr=0.1, rho=0.05 if method=="FedSAM" else 0.0,
                      seed=42, rounds=1, stage="validation", aggregation="default", label=method+"_benchmark")
        tick = time.perf_counter()
        result = execute_case(root, config, cifar10_train, training, loader)
        measurements.append({"method":method,"wall_seconds":time.perf_counter()-tick,**result["rounds"][0]})
        atomic_json(root / "benchmark.json", measurements)
    print("BENCHMARK_JSON",json.dumps(measurements),flush=True)
else:
    if args.gpus and len(args.gpus)>1:
        from parallel_cases import install
        install(globals(),SETTINGS,args,args.gpus)
    result = run_experiment_suite(SETTINGS, cifar10_train, cifar10_test)
    print("COMPLETED", result["root"], flush=True)
