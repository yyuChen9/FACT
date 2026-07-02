import argparse
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from tqdm import tqdm

import utils.evaluate as evaluate
from dataloaders.component import get_medical_prior, define_backbone
from dataloaders.loader_utils import get_dataloader
from networks.FACTNet import FACTNet
from utils.fuzzy_loss import (
    SetLoss,
    point_loss,
)

run = None

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', dest='data_set',
                    choices=['ODIR', 'NIH', 'RSNA', 'CXR-LT', 'CXR-LT-clean'],
                    default='ODIR', help='dataset name')
parser.add_argument('--exp', type=str,
                    default='FACTNet', help='experiment name')
parser.add_argument('--backbone', type=str,
                    default='resnet50', help='backbone network')
parser.add_argument('--tau', type=float,
                    default=0.5, help='temperature for contrastive loss')
parser.add_argument('--alpha', type=float, default=1.0,
                    help='weight of set loss in fuzzy loss')
parser.add_argument('--gamma', type=float, default=1.0,
                    help='weight of commitment loss in total loss')
parser.add_argument('--dim_feedforward', type=int,
                    default=512, help='feedforward dimension of transformer')
parser.add_argument('--num_vps_bases', type=int,
                    default=128, help='number of vps bases')
parser.add_argument('--base_lr', type=float,  default=1e-4,
                    help='segmentation network learning rate')
parser.add_argument('--max_epochs', type=int,
                    default=100, help='maximum epoch number to train')
parser.add_argument('--seed', type=int,  default=1234, help='random seed')


parser.add_argument('--data-root', type=Path, default=Path('./datasets'),
                    help='root containing raw dataset directories')
parser.add_argument('--metadata-root', type=Path, default=Path('./data'),
                    help='root containing splits and medical priors')
parser.add_argument('--output-dir', type=Path, default=Path('./checkpoints'),
                    help='directory for checkpoints and logs')
parser.add_argument('--scale_size', type=int, nargs=2, default=[256, 256],
                    help='patch size of network input')
parser.add_argument('--patch_size', type=int, nargs=2, default=[224, 224],
                    help='patch size of network input')
parser.add_argument('--workers', type=int,  default=4,
                    help='num workers')
parser.add_argument('--batch_size', type=int, default=16,
                    help='batch_size per gpu')
parser.add_argument('--deterministic', type=int,  default=1,
                    help='whether use deterministic training')
parser.add_argument('--wandb', action='store_true',
                    help='enable Weights & Biases logging')
parser.add_argument('--wandb-project', default='FACTNet',
                    help='Weights & Biases project name')
args = parser.parse_args()
if args.alpha < 0:
    parser.error('--alpha must be non-negative')
if args.gamma < 0:
    parser.error('--gamma must be non-negative')
if args.tau <= 0:
    parser.error('--tau must be positive')

dataset_specs = {
    'ODIR': {'num_classes': 8, 'folder': 'ODIR'},
    'NIH': {'num_classes': 14, 'folder': 'NIH_Chest_Full'},
    'RSNA': {'num_classes': 5, 'folder': 'RSNA'},
    'CXR-LT': {'num_classes': 40, 'folder': 'CXR-LT'},
    'CXR-LT-clean': {'num_classes': 26, 'folder': 'CXR-LT-clean'},
}
dataset_spec = dataset_specs[args.data_set]
args.num_classes = dataset_spec['num_classes']
args.dataset_dir = args.data_root / dataset_spec['folder']
args.metadata_dir = args.metadata_root / args.data_set

if args.data_set == 'NIH':
    args.scale_size = [512, 512]
    args.patch_size = [448, 448]

set_loss_fn = SetLoss()


def train(args, snapshot_path):
    max_epochs = args.max_epochs


    loader_train_unhealthy, loader_val = get_dataloader(args)

    text_token, correlation_matrix = get_medical_prior(args)
    text_token = text_token.cuda()
    correlation_matrix = correlation_matrix.cuda()

    backbone, backbone_dim = define_backbone(args)

    model = FACTNet(
        args.num_classes,
        text_tokens=text_token,
        backbone=backbone,
        corr_matrix=correlation_matrix,
        backbone_dim=backbone_dim,
        dim_feedforward=args.dim_feedforward,
        num_vps_bases=args.num_vps_bases,
        tau=args.tau,
    ).cuda()

    optimizer = optim.Adam(model.parameters(), lr=args.base_lr, betas=(0.9, 0.999), weight_decay=1e-4)

    best_metrics = {}
    best_all_metrics = {}
    best_epoch = 0
    best_score = float('-inf')
    best_all_scores = float('-inf')

    epoch_loss_list = []
    epoch_val_loss_list = []

    for epoch_num in range(1, max_epochs + 1):
        logging.info('======================== {} ========================'.format(epoch_num))
        for param_group in optimizer.param_groups:
            logging.info('LR: {}'.format(param_group['lr']))

        all_preds, all_targs, train_log = run_epoch(args, model, unhealthy_loader=loader_train_unhealthy, optimizer=optimizer,
                                         desc='Training', train=True)
        logging.info(
            'train.log -epoch [%d], total_loss: %.6f, fuzzy_loss: %.6f, '
            'point_loss: %.6f, set_loss: %.6f, commit_loss: %.6f',
            epoch_num,
            train_log['loss'],
            train_log['fuzzy_loss'],
            train_log['point_loss'],
            train_log['set_loss'],
            train_log['commit_loss'],
        )

        all_preds, all_targs, valid_log = run_epoch(args, model, unhealthy_loader=loader_val, optimizer=None, desc='Validating',
                                         train=False)
        logging.info('output valid metric:')
        global_metrics_dict, local_metrics_dict = evaluate.Metrics(all_predictions=all_preds, all_targets=all_targs)

        logging.info('********** Validating **************')
        logging.info('valid.log -epoch [{}], valid_loss: {}'.format(epoch_num, valid_log['loss']))

        final_score = (global_metrics_dict['mAP'] + global_metrics_dict['f1'] + global_metrics_dict['auc']) / 3.0
        logging.info('valid.log -epoch [{:d}], valid_mean: {:0.4f}'.format(epoch_num, final_score*100))
        logging.info('valid.log -epoch [{:d}], valid_kappa: {:0.4f}'.format(epoch_num, global_metrics_dict['kappa']*100))
        logging.info('valid.log -epoch [{:d}], valid_auc: {:0.4f}'.format(epoch_num, global_metrics_dict['auc']*100))
        logging.info('valid.log -epoch [{:d}], valid_f1: {:0.4f}'.format(epoch_num, global_metrics_dict['f1']*100))
        logging.info('valid.log -epoch [{:d}], valid_mAP: {:0.4f}'.format(epoch_num, global_metrics_dict['mAP']*100))
        logging.info('valid.log -epoch [{:d}], valid_recall: {:0.4f}'.format(epoch_num, global_metrics_dict['mAR']*100)) 
        logging.info('valid.log -epoch [{:d}], valid_acc: {:0.4f}'.format(epoch_num, global_metrics_dict['mAC']*100))
        logging.info('valid.log -epoch [{:d}], valid_fdr: {:0.4f}'.format(epoch_num, global_metrics_dict['fdr']*100))
        logging.info('valid.log -epoch [{:d}], valid_npv: {:0.4f}'.format(epoch_num, global_metrics_dict['npv']*100))

        logging.info('**********************************')

        if run is not None:
            run.log({
                "train/total_loss": train_log['loss'],
                "train/fuzzy_loss": train_log['fuzzy_loss'],
                "train/point_loss": train_log['point_loss'],
                "train/set_loss": train_log['set_loss'],
                "train/commit_loss": train_log['commit_loss'],
                "valid/total_loss": valid_log['loss'],
                "valid/fuzzy_loss": valid_log['fuzzy_loss'],
                "valid/point_loss": valid_log['point_loss'],
                "valid/set_loss": valid_log['set_loss'],
                "valid/commit_loss": valid_log['commit_loss'],
                "valid/kappa": float(global_metrics_dict['kappa']),
                "valid/f1": float(global_metrics_dict['f1']),
                "valid/auc": float(global_metrics_dict['auc']),
                "valid/recall": float(global_metrics_dict['mAR']),
                "valid/precision": float(global_metrics_dict['mAP']),
                "valid/accuracy": float(global_metrics_dict['mAC']),
                "valid/mean": float(final_score),
                "epoch": epoch_num,
            }, step=epoch_num)

        epoch_loss_list.append(train_log['loss'])
        epoch_val_loss_list.append(valid_log['loss'])
        np.save(snapshot_path / 'train_loss.npy', epoch_loss_list)
        np.save(snapshot_path / 'val_loss.npy', epoch_val_loss_list)


        logging.info('AP: {}'.format([round(float(x) * 100, 2) for x in local_metrics_dict['AP']]))
        logging.info('Recall: {}'.format([round(float(x) * 100, 2) for x in local_metrics_dict['Recall']]))
        logging.info('F1: {}'.format([round(float(x) * 100, 2) for x in local_metrics_dict['F1']]))
        logging.info('AUC: {}'.format([round(float(x) * 100, 2) for x in local_metrics_dict['AUC']]))
        logging.info('ACC: {}'.format([round(float(x) * 100, 2) for x in local_metrics_dict['ACC']]))
        logging.info('**********************************')    

        if np.mean(local_metrics_dict['AUC']) > best_all_scores:
            best_all_scores = np.mean(local_metrics_dict['AUC'])
            best_all_metrics = local_metrics_dict

        if final_score > best_score:
            best_score = final_score
            best_metrics = global_metrics_dict
            best_epoch = epoch_num
            save_dict = {
                'epoch': epoch_num,
                'state_dict': model.state_dict(),
                'score': best_score,
            }
            save = snapshot_path / 'best_model.pth'
            torch.save(save_dict, save)
            np.save(snapshot_path / 'predictions.npy', all_preds)
            np.save(snapshot_path / 'targets.npy', all_targs)
        logging.info(f'best model epoch [{best_epoch}]')
        logging.info('************ Result *************')
        logging.info('best_mean: {:0.2f}'.format(best_score*100))
        logging.info('best_kappa: {:0.2f}'.format(best_metrics['kappa']*100))
        logging.info('best_auc: {:0.2f}'.format(best_metrics['auc']*100))
        logging.info('best_f1: {:0.2f}'.format(best_metrics['f1']*100))
        logging.info('best_mAP: {:0.2f}'.format(best_metrics['mAP']*100))
        logging.info('best_recall: {:0.2f}'.format(best_metrics['mAR']*100)) 
        logging.info('best_acc: {:0.2f}'.format(best_metrics['mAC']*100))
        logging.info('best_ham: {:0.2f}'.format(best_metrics['ham']*100))
        logging.info('best_ece: {:0.2f}'.format(best_metrics['ece']*100))
        logging.info('best_mse: {:0.2f}'.format(best_metrics['mse']*100))
        logging.info('best_cer: {:0.2f}'.format(best_metrics['cer']*100))
        logging.info('best_fdr: {:0.2f}'.format(best_metrics['fdr']*100))
        logging.info('best_npv: {:0.2f}'.format(best_metrics['npv']*100))
        logging.info('**********************************')
        logging.info('best_AP: {}'.format([round(float(x) * 100, 2) for x in best_all_metrics['AP']]))
        logging.info('best_Recall: {}'.format([round(float(x) * 100, 2) for x in best_all_metrics['Recall']]))
        logging.info('best_F1: {}'.format([round(float(x) * 100, 2) for x in best_all_metrics['F1']]))
        logging.info('best_AUC: {}'.format([round(float(x) * 100, 2) for x in best_all_metrics['AUC']]))
        logging.info('best_ACC: {}'.format([round(float(x) * 100, 2) for x in best_all_metrics['ACC']]))
        logging.info('**********************************')
    return "Training Finished!"

def run_epoch(args, model, unhealthy_loader, optimizer, desc, train):
    if train:
        model.train()
        optimizer.zero_grad()
    else:
        model.eval()

    all_predictions = np.zeros((len(unhealthy_loader.dataset), args.num_classes))
    all_targets = np.zeros((len(unhealthy_loader.dataset), args.num_classes))

    loss_lists = {
        'loss': [],
        'fuzzy_loss': [],
        'point_loss': [],
        'set_loss': [],
        'commit_loss': [],
    }
    start_idx = 0
    for batch in tqdm(unhealthy_loader, mininterval=0.5, desc=desc, leave=True):

        image, label = batch["image"], batch["label"]

        label = label.cuda().float()
        if isinstance(image, list):
            image = list(img.cuda() for img in image)
        else:
            image = image.cuda().float()
        if isinstance(image, list):
            bs = image[0].shape[0]
        else:
            bs = image.shape[0]

        if train:
            if isinstance(image, list):
                if random.random() < 0.5:
                    membership, commit_loss = model((image[0], image[1]))
                else:
                    membership, commit_loss = model((image[1], image[0]))
            else:
                membership, commit_loss = model(image)

        else:
            with torch.no_grad():
                if isinstance(image, list):
                    membership, commit_loss = model((image[0], image[1]))
                else:
                    membership, commit_loss = model(image)

        point_loss_value = point_loss(membership, label)
        set_loss_value = set_loss_fn(membership, label)
        fuzzy_loss = point_loss_value + args.alpha * set_loss_value
        loss = fuzzy_loss + args.gamma * commit_loss

        loss_lists['loss'].append(loss.item())
        loss_lists['fuzzy_loss'].append(fuzzy_loss.item())
        loss_lists['point_loss'].append(point_loss_value.item())
        loss_lists['set_loss'].append(set_loss_value.item())
        loss_lists['commit_loss'].append(commit_loss.item())

        if train:
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        end_idx = start_idx + bs
        all_predictions[start_idx:end_idx] = membership.detach().cpu().numpy()
        all_targets[start_idx:end_idx] = label.detach().cpu().numpy()
        start_idx = end_idx
    train_log = {name: np.mean(values) for name, values in loss_lists.items()}
    return all_predictions, all_targets, train_log


if __name__ == "__main__":
    if args.wandb:
        import wandb

        wandb_config = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        }
        run = wandb.init(project=args.wandb_project, config=wandb_config)
        run.name = f"{args.data_set}-{args.exp.strip('/').replace('/', '-')}-{args.seed}"

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)

    snapshot_path = args.output_dir / args.data_set / args.exp
    snapshot_path.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(filename=snapshot_path / 'log.txt', level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    train(args, snapshot_path)
    if run is not None:
        run.finish()
