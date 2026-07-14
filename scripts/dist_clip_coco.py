import argparse
import datetime
import logging
import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '0' 
import random
import sys
sys.path.append(".")
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from datasets import coco
from utils.losses import get_aff_loss
from utils import evaluate
from utils.AverageMeter import AverageMeter
from utils.camutils import cams_to_affinity_label
from utils.optimizer import PolyWarmupAdamW
from WeCLIP_Plus.model_attn_aff_coco import WeCLIP_Plus
from WeCLIP_Plus.dice_loss import DiceLoss

import json
from j_utils.loss import Difference_Regularization_Learning_loss

from bnmorph.bnmorph import BNMorph

from j_utils.edge import compute_uncertainty_mask, extract_depth_edges, extract_semantic_edges
from j_utils.loss import alignment_loss_kl
from j_utils.weight import get_gaussian_weight
from j_utils.radius import get_dynamic_radius

parser = argparse.ArgumentParser()
parser.add_argument("--config",
                    default='coco_attn_reg.yaml',
                    type=str,
                    help="config")
parser.add_argument("--seg_detach", action="store_true", help="detach seg")
parser.add_argument("--work_dir", default=None, type=str, help="work_dir")
parser.add_argument("--radius", default=8, type=int, help="radius")
parser.add_argument("--crop_size", default=320, type=int, help="crop_size")

parser.add_argument("--validate_eval",help="if set, validate stage set model.eval()",action="store_true")

parser.add_argument("--logits_scale",help="if set, set specific logits scale",action="store_true")
parser.add_argument("--middle_dim", default=128, type=int, help="middle_dim")
parser.add_argument("--scale_factor", default=2, type=int, help="scale_factor")

parser.add_argument("--load_depth",help="if set, Dataset load depth image",action="store_true")

parser.add_argument("--DRL_loss",help="if set, use DRL loss",action="store_true")
parser.add_argument("--DRL_loss_weight", default=0.5, type=float, help="DRL_loss_weight")
parser.add_argument("--loss_kernel_size", default=3, type=int, help="loss_kernel_size")
parser.add_argument("--loss_feature_distance_metric", default='CS', type=str, help="loss_feature_distance_metric")
parser.add_argument("--loss_high_weight", default=1.0, type=float, help="loss_high_weight")
parser.add_argument("--loss_low_weight", default=1.0, type=float, help="loss_low_weight")
parser.add_argument("--loss_depth_diff_thresh_high", default=0.8, type=float, help="depth_diff_thresh_high")
parser.add_argument("--loss_depth_diff_thresh_low", default=0.2, type=float, help="depth_diff_thresh_low")
parser.add_argument("--loss_depth_gamma", default=2.0, type=float, help="depth_gamma")

parser.add_argument("--LMP_loss",help="if set, use LMP loss",action="store_true")
parser.add_argument("--LMP_loss_weight", default=1.0, type=float, help="LMP_loss_weight")
parser.add_argument("--searchRange", default='[7.0,1.0]', type=str, help="searchRange(e.g., '[7.0,1.0]')")

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(seed) 
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8' 
    torch.use_deterministic_algorithms(True, warn_only=True) 


def setup_logger(filename='test.log'):
    ## setup logger
    logFormatter = logging.Formatter('%(asctime)s - %(filename)s - %(levelname)s: %(message)s')
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    fHandler = logging.FileHandler(filename, mode='w')
    fHandler.setFormatter(logFormatter)
    logger.addHandler(fHandler)

    cHandler = logging.StreamHandler()
    cHandler.setFormatter(logFormatter)
    logger.addHandler(cHandler)

def cal_eta(time0, cur_iter, total_iter):
    time_now = datetime.datetime.now()
    time_now = time_now.replace(microsecond=0)

    scale = (total_iter-cur_iter) / float(cur_iter)
    delta = (time_now - time0)
    eta = (delta*scale)
    time_fin = time_now + eta
    eta = time_fin.replace(microsecond=0) - time_now
    return str(delta), str(eta)


def validate(model=None, data_loader=None, cfg=None, args=None): 
    # model.eval() 
    if args.validate_eval:
        model.eval()

    preds, gts, cams, aff_gts = [], [], [], []
    seg_hist = np.zeros((81, 81))
    cam_hist = np.zeros((81, 81))
    num=0
    for _, data in tqdm(enumerate(data_loader),
                        total=len(data_loader), ncols=100, ascii=" >="):
        # name, inputs, labels, cls_label = data
        if args.load_depth:
            name, inputs, labels, cls_label, depth = data
        else:
            name, inputs, labels, cls_label = data

        inputs = inputs.cuda()
        labels = labels.cuda()

        b,c,h,w = inputs.shape
        if (h//cfg.clip_init.clip_flag==0) and (w//cfg.clip_init.clip_flag)==0:
            inputs = inputs
        else:
            new_h = round(h/cfg.clip_init.clip_flag)*cfg.clip_init.clip_flag
            new_w = round(w/cfg.clip_init.clip_flag)*cfg.clip_init.clip_flag
            inputs = F.interpolate(inputs, size=(new_h, new_w), mode='bilinear', align_corners=False)


        # segs, cam, attn_loss = model(inputs, name, 'val')

        # resized_segs = F.interpolate(segs, size=labels.shape[1:], mode='bilinear', align_corners=False)

        # preds += list(torch.argmax(resized_segs, dim=1).cpu().numpy().astype(np.int16))
        # cams += list(cam.cpu().numpy().astype(np.int16))
        # gts += list(labels.cpu().numpy().astype(np.int16))

        # segs_clip, segs_dino = model(inputs, name, mode='val')
        if args.validate_eval: 
            segs_clip,segs_dino = model(inputs, name, 'val')
        else:
            segs_clip,segs_dino, middle_clip, middle_dino = model(inputs, name, 'val')

        segs = 0.5 * segs_clip + 0.5 * segs_dino

        resized_segs = F.interpolate(segs, size=labels.shape[1:], mode='bilinear', align_corners=False)

        preds += list(torch.argmax(resized_segs, dim=1).cpu().numpy().astype(np.int16))
        # cams += list(cam.cpu().numpy().astype(np.int16)) 
        gts += list(labels.cpu().numpy().astype(np.int16))

        num += 1

        if num % 1000 == 0:
            seg_hist, seg_score = evaluate.scores(gts, preds, seg_hist, num_classes=81) 
            # cam_hist, cam_score = evaluate.scores(gts, cams, cam_hist, num_classes=81) 
            preds, gts, cams, aff_gts = [], [], [], []

    seg_hist, seg_score = evaluate.scores(gts, preds, seg_hist, num_classes=81)
    # cam_hist, cam_score = evaluate.scores(gts, cams, cam_hist, num_classes=81)
    model.train()

    torch.cuda.empty_cache() 

    return seg_score # , cam_score


def get_seg_loss(pred, label, ignore_index=255):
    bg_label = label.clone()
    bg_label[label!=0] = ignore_index
    bg_loss = F.cross_entropy(pred, bg_label.type(torch.long), ignore_index=ignore_index)
    fg_label = label.clone()
    fg_label[label==0] = ignore_index
    fg_loss = F.cross_entropy(pred, fg_label.type(torch.long), ignore_index=ignore_index)

    return (bg_loss + fg_loss) * 0.5


def get_mask_by_radius(h=20, w=20, radius=8):
    hw = h * w
    mask  = np.zeros((hw, hw))
    for i in range(hw):
        _h = i // w
        _w = i % w

        _h0 = max(0, _h - radius)
        _h1 = min(h, _h + radius+1)
        _w0 = max(0, _w - radius)
        _w1 = min(w, _w + radius+1)
        for i1 in range(_h0, _h1):
            for i2 in range(_w0, _w1):
                _i2 = i1 * w + i2
                mask[i, _i2] = 1
                mask[_i2, i] = 1

    return mask



def train(cfg, args): 
    num_workers = 10
    
    time0 = datetime.datetime.now()
    time0 = time0.replace(microsecond=0)
    
    if args.load_depth:
        train_dataset = coco.CocoClsDataset(
            root_dir=cfg.dataset.root_dir,
            name_list_dir=cfg.dataset.name_list_dir,
            split=cfg.train.split,
            stage='train',
            aug=True,
            resize_range=cfg.dataset.resize_range,
            rescale_range=cfg.dataset.rescale_range,
            crop_size=cfg.dataset.crop_size,
            img_fliplr=True,
            ignore_index=cfg.dataset.ignore_index,
            num_classes=cfg.dataset.num_classes,
            load_depth=args.load_depth, 
        )
        val_dataset = coco.CocoSegDataset(
            root_dir=cfg.dataset.root_dir,
            name_list_dir=cfg.dataset.name_list_dir,
            split=cfg.val.split,
            stage='val',
            aug=False,
            ignore_index=cfg.dataset.ignore_index,
            num_classes=cfg.dataset.num_classes,
            load_depth=args.load_depth, 
        )
    else:
        train_dataset = coco.CocoClsDataset(
            root_dir=cfg.dataset.root_dir,
            name_list_dir=cfg.dataset.name_list_dir,
            split=cfg.train.split,
            stage='train',
            aug=True,
            resize_range=cfg.dataset.resize_range,
            rescale_range=cfg.dataset.rescale_range,
            crop_size=cfg.dataset.crop_size,
            img_fliplr=True,
            ignore_index=cfg.dataset.ignore_index,
            num_classes=cfg.dataset.num_classes,
        )

        val_dataset = coco.CocoSegDataset(
            root_dir=cfg.dataset.root_dir,
            name_list_dir=cfg.dataset.name_list_dir,
            split=cfg.val.split,
            stage='val',
            aug=False,
            ignore_index=cfg.dataset.ignore_index,
            num_classes=cfg.dataset.num_classes,
        )

    train_loader = DataLoader(train_dataset,
                              batch_size=cfg.train.samples_per_gpu,
                              shuffle=True,
                              num_workers=num_workers,
                              pin_memory=False,
                              drop_last=True,
                              prefetch_factor=4)

    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            num_workers=num_workers,
                            pin_memory=False,
                            drop_last=False)

    if args.logits_scale: #j
        model = WeCLIP_Plus(
            num_classes=cfg.dataset.num_classes,
            clip_model=cfg.clip_init.clip_pretrain_path,
            dino_model=cfg.dino_init.dino_model,
            dino_fts_dim=cfg.dino_init.dino_fts_fuse_dim,
            decoder_layers=cfg.dino_init.decoder_layer,
            embedding_dim=cfg.clip_init.embedding_dim,
            in_channels=cfg.clip_init.in_channels,
            dataset_root_path=cfg.dataset.root_dir,
            clip_flag=cfg.clip_init.clip_flag,
            device='cuda',
            middle_dim = args.middle_dim, 
            scale_factor = args.scale_factor 
        )
    else:
        model = WeCLIP_Plus(
            num_classes=cfg.dataset.num_classes,
            clip_model=cfg.clip_init.clip_pretrain_path,
            dino_model=cfg.dino_init.dino_model,
            dino_fts_dim=cfg.dino_init.dino_fts_fuse_dim,
            decoder_layers=cfg.dino_init.decoder_layer,
            embedding_dim=cfg.clip_init.embedding_dim,
            in_channels=cfg.clip_init.in_channels,
            dataset_root_path=cfg.dataset.root_dir,
            clip_flag=cfg.clip_init.clip_flag,
            device='cuda'
        )
    logging.info('\nNetwork config: \n%s'%(model))
    param_groups = model.get_param_groups()
    model.cuda()

    mask_size = int(cfg.dataset.crop_size // 16)
    attn_mask = get_mask_by_radius(h=mask_size, w=mask_size, radius=args.radius)
    writer = SummaryWriter(cfg.work_dir.tb_logger_dir)

    optimizer = PolyWarmupAdamW(
        params=[
            {
                "params": param_groups[0],
                "lr": cfg.optimizer.learning_rate,
                "weight_decay": cfg.optimizer.weight_decay,
            },
            {
                "params": param_groups[1],
                "lr": 0.0,
                "weight_decay": 0.0,
            },
            {
                "params": param_groups[2],
                "lr": cfg.optimizer.learning_rate*10,
                "weight_decay": cfg.optimizer.weight_decay,
            },
            {
                "params": param_groups[3],
                "lr": cfg.optimizer.learning_rate*10,
                "weight_decay": cfg.optimizer.weight_decay,
            },
        ],
        lr = cfg.optimizer.learning_rate,
        weight_decay = cfg.optimizer.weight_decay,
        betas = cfg.optimizer.betas,
        warmup_iter = cfg.scheduler.warmup_iter,
        max_iter = cfg.train.max_iters,
        warmup_ratio = cfg.scheduler.warmup_ratio,
        power = cfg.scheduler.power
    )
    logging.info('\nOptimizer: \n%s' % optimizer)

    train_loader_iter = iter(train_loader)

    avg_meter = AverageMeter()
    criterion_dice = DiceLoss().cuda()

    if args.DRL_loss:
        DRL_loss = Difference_Regularization_Learning_loss(kernel_size = args.loss_kernel_size,
                                                       feature_distance_metric = args.loss_feature_distance_metric,
                                                       high_weight = args.loss_high_weight,
                                                       low_weight = args.loss_low_weight,
                                                       depth_diff_thresh_high = args.loss_depth_diff_thresh_high,
                                                       depth_diff_thresh_low = args.loss_depth_diff_thresh_low,
                                                       depth_gamma = args.loss_depth_gamma,
                                                       )

    for n_iter in range(cfg.train.max_iters):
        
        try:
            if args.load_depth:
                img_name, inputs, cls_labels, img_box, depth = next(train_loader_iter)
            else:
                img_name, inputs, cls_labels, img_box = next(train_loader_iter)
        except:
            train_loader_iter = iter(train_loader)
            if args.load_depth:
                img_name, inputs, cls_labels, img_box, depth = next(train_loader_iter)
            else:
                img_name, inputs, cls_labels, img_box = next(train_loader_iter)

        # segs_clip, segs_dino, cam, attn_pred = model(inputs.cuda(), img_name)
        segs_clip, segs_dino, cam, attn_pred, middle_clip, middle_dino = model(inputs.cuda(), img_name) 

        pseudo_label = cam.detach() 

        # segs= 0.5*segs_clip+0.5*segs_dino
        segs_ori= 0.5*segs_clip+0.5*segs_dino 

        # segs = F.interpolate(segs, size=pseudo_label.shape[1:], mode='bilinear', align_corners=False)
        segs = F.interpolate(segs_ori, size=pseudo_label.shape[1:], mode='bilinear', align_corners=False) 

        segs_clip = F.interpolate(segs_clip, size=pseudo_label.shape[1:], mode='bilinear', align_corners=False)
        segs_dino = F.interpolate(segs_dino, size=pseudo_label.shape[1:], mode='bilinear', align_corners=False)

        pred_clip_max, pred_label_clip = torch.max(F.softmax(segs_clip, dim=1), dim=1)
        pred_dino_max, pred_label_dino = torch.max(F.softmax(segs_dino, dim=1), dim=1)
        pred_max, pred_label_seg = torch.max(F.softmax(segs, dim=1), dim=1)

        fts_cam = cam.clone().detach() 

        aff_label = cams_to_affinity_label(fts_cam, mask=attn_mask, ignore_index=cfg.dataset.ignore_index)
        attn_loss, pos_count, neg_count = get_aff_loss(attn_pred, aff_label)

        if n_iter > 40000:
            pseudo_label[pred_max>0.75] = pred_label_seg[pred_max>0.75]

        seg_loss = get_seg_loss(segs, pseudo_label.type(torch.long), ignore_index=cfg.dataset.ignore_index)
        seg_loss2 = criterion_dice(segs, pseudo_label.type(torch.long))

        seg_clip_loss2 = get_seg_loss(segs_clip, pred_label_dino.type(torch.long), ignore_index=cfg.dataset.ignore_index)
        seg_dino_loss2 = get_seg_loss(segs_dino, pred_label_clip.type(torch.long), ignore_index=cfg.dataset.ignore_index)

        loss = 1 * seg_loss + 0.1 * attn_loss + 0.1 * seg_clip_loss2 + 0.1 * seg_dino_loss2 + 1 * seg_loss2

        avg_meter.add({'seg_loss': seg_loss.item(), 'attn_loss': attn_loss.item()})

        depth = depth[:,:,:,0].unsqueeze(1).to('cuda') 
        if args.DRL_loss:
            depth_DRL = F.interpolate(depth, size=middle_clip.shape[2:], mode='bilinear', align_corners=False) # torch.Size([4, 1, 20, 20])

            loss_clip = DRL_loss(middle_clip, depth_DRL, segs_ori) 
            loss_dino = DRL_loss(middle_dino, depth_DRL, segs_ori)

            weight_loss = args.DRL_loss_weight
        
            loss += weight_loss * loss_clip + weight_loss * loss_dino 
            avg_meter.add({'loss_clip': loss_clip.item(), 'loss_dino': loss_dino.item()})
        
        if args.LMP_loss:
            radius = get_dynamic_radius(n_iter, r_max=args.searchRange[0], r_min=args.searchRange[1], gamma=0.001) 

            bnmorph = BNMorph(height=320, width=320,
                              serachWidth=radius, 
                              searchHeight=radius, 
                              sparsityRad=2, 
                              senseRange=20, 
                              pixel_distance_weight=24, 
                              alpha_distance_weight=0.7, 
                              pixel_mulline_distance_weight=1.9, 
                              alpha_padding=1.6
                              ).cuda()

            uncert_mask = compute_uncertainty_mask(segs, tau_low=0.25, tau_high=0.75)
            sem_edge = extract_semantic_edges(segs, uncert_mask)
            dep_edge = extract_depth_edges(depth, uncert_mask, tau_depth=0.1)

            morphedx, morphedy, _ = bnmorph.find_corresponding_pts(sem_edge, dep_edge)

            grid = torch.cat([morphedx, morphedy], dim=1).permute(0, 2, 3, 1)  # [B, H, W, 2]
            grid = 2 * grid / torch.tensor([320 - 1, 320 - 1]).to('cuda') - 1

            segs_morphed = F.grid_sample(segs.detach(), grid, padding_mode="border")

            LMP_loss = alignment_loss_kl(segs_morphed, segs, 
                                             temperature=4.0,
                                             reduction='mean' #'batchmean'
                                             )

            LMP_loss_weight = get_gaussian_weight(n_iter, warmup_iters=10000, lambda_max=args.LMP_loss_weight)
        
            loss += LMP_loss_weight * LMP_loss
            avg_meter.add({'LMP_loss': LMP_loss.item()})

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if (n_iter + 1) % cfg.train.log_iters == 0:
            
            delta, eta = cal_eta(time0, n_iter+1, cfg.train.max_iters)
            cur_lr = optimizer.param_groups[0]['lr']

            preds = torch.argmax(segs,dim=1).cpu().numpy().astype(np.int16)
            gts = pseudo_label.cpu().numpy().astype(np.int16)

            seg_mAcc = (preds==gts).sum()/preds.size


            logging.info("Iter: %d; Elasped: %s; ETA: %s; LR: %.3e;, pseudo_seg_loss: %.4f, attn_loss: %.4f, pseudo_seg_mAcc: %.4f"%(n_iter+1, delta, eta, cur_lr, avg_meter.pop('seg_loss'), avg_meter.pop('attn_loss'), seg_mAcc))

            writer.add_scalars('train/loss',  {"seg_loss": seg_loss.item(), "attn_loss": attn_loss.item()}, global_step=n_iter)

            if args.DRL_loss:
                logging.info("loss_clip: %.4f, loss_dino: %.4f"%(avg_meter.pop('loss_clip'), avg_meter.pop('loss_dino'))) 
                writer.add_scalars('train/loss',  {'loss_clip': loss_clip.item(), 'loss_dino': loss_dino.item()}, global_step=n_iter)

            if args.LMP_loss:
                logging.info("bnmorph_loss: %.8f"%(avg_meter.pop('LMP_loss'))) 
                writer.add_scalars('train/loss',  {'LMP_loss': LMP_loss.item()}, global_step=n_iter)

        # # debug
        # logging.info('Validating...')
        # seg_score = validate(model=model, data_loader=val_loader, cfg=cfg, args=args) 
        # sys.exit()

        if (n_iter + 1) % cfg.train.eval_iters == 0:
            ckpt_name = os.path.join(cfg.work_dir.ckpt_dir, "wetr_iter_%d.pth"%(n_iter+1))
            logging.info('Validating...')
            # seg_score, cam_score = validate(model=model, data_loader=val_loader, cfg=cfg, args=args) 
            seg_score = validate(model=model, data_loader=val_loader, cfg=cfg, args=args) 
            # logging.info("cams score:")
            # logging.info(cam_score)
            logging.info("segs score:")
            logging.info(seg_score)

            if (n_iter + 1) > 40000:
                torch.save(model.state_dict(), ckpt_name)

    return True


if __name__ == "__main__":

    args = parser.parse_args()

    args.searchRange = json.loads(args.searchRange) 

    cfg = OmegaConf.load(args.config)
    cfg.dataset.crop_size = args.crop_size

    if args.work_dir is not None:
        cfg.work_dir.dir = args.work_dir

    timestamp = "{0:%Y-%m-%d-%H-%M}".format(datetime.datetime.now())

    cfg.work_dir.ckpt_dir = os.path.join(cfg.work_dir.dir, cfg.work_dir.ckpt_dir, timestamp)
    cfg.work_dir.pred_dir = os.path.join(cfg.work_dir.dir, cfg.work_dir.pred_dir)
    cfg.work_dir.tb_logger_dir = os.path.join(cfg.work_dir.dir, cfg.work_dir.tb_logger_dir, timestamp)

    os.makedirs(cfg.work_dir.ckpt_dir, exist_ok=True)
    os.makedirs(cfg.work_dir.pred_dir, exist_ok=True)
    os.makedirs(cfg.work_dir.tb_logger_dir, exist_ok=True)

    setup_logger(filename=os.path.join(cfg.work_dir.dir, timestamp+'.log'))

    logging.info(f"validate_eval: {args.validate_eval}")
    logging.info(f"logits_scale: {args.logits_scale}")
    if args.logits_scale:
        logging.info(f"middle_dim: {args.middle_dim}")
        logging.info(f"scale_factor: {args.scale_factor}")
    logging.info(f"load_depth: {args.load_depth}")
    logging.info(f"DRL_loss: {args.DRL_loss}")
    if args.DRL_loss:
        logging.info(f"DRL_loss_weight: {args.DRL_loss_weight}")
        logging.info(f"loss_kernel_size: {args.loss_kernel_size}")
        logging.info(f"loss_feature_distance_metric: {args.loss_feature_distance_metric}")
        logging.info(f"loss_high_weight: {args.loss_high_weight}")
        logging.info(f"loss_low_weight: {args.loss_low_weight}")
        logging.info(f"loss_depth_diff_thresh_high: {args.loss_depth_diff_thresh_high}")
        logging.info(f"loss_depth_diff_thresh_low: {args.loss_depth_diff_thresh_low}")
        logging.info(f"loss_depth_gamma: {args.loss_depth_gamma}")
    logging.info(f"LMP_loss: {args.LMP_loss}")
    if args.LMP_loss:
        logging.info(f"LMP_loss_weight:{args.LMP_loss_weight}")
        logging.info(f"searchRange:{args.searchRange}")

    logging.info('\nargs: %s' % args)
    logging.info('\nconfigs: %s' % cfg)

    setup_seed(1)
    train(cfg=cfg, args=args) 
