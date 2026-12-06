
## exp000
- **timestamp**: 2026-12-05T14:41:25.929630+00:00
- **metric**: 0.304326
- **lower_is_better**: True
- **is_bug**: False
- **summary**: TextCNN+Adam(1e-3) 基线：val_loss=0.3043, val_acc=0.9589, 60s 内跑了 698 epochs（68k 步）。后期 val_loss 从 0.294 缓慢爬升到 0.304，轻度过拟合，dropout=0/wd=0 无正则。
- **tags**: ['baseline', 'textcnn']

## exp001
- **timestamp**: 2026-12-05T14:43:55.258252+00:00
- **metric**: 0.304622
- **lower_is_better**: True
- **is_bug**: False
- **summary**: dropout 0.0->0.5：val_loss=0.3046 vs 基线 0.3043，val_acc 升到 0.964 但 val_loss 没降（+0.0003 < 阈值 0.002）。700 epochs 长训练下 dropout 不足以压制最终过拟合。discard。
- **parent_id**: exp000
- **tags**: ['dropout']

## exp002
- **timestamp**: 2026-12-05T14:45:25.779924+00:00
- **metric**: 0.106369
- **lower_is_better**: True
- **is_bug**: False
- **summary**: weight_decay 0->1e-3：val_loss 0.3043->0.1064（-0.198，远超阈值）。曲线尾部平稳无爬升，过拟合被有效压制，val_acc 0.9614。keep，成为新最佳。
- **parent_id**: exp000
- **tags**: ['weight_decay']

## exp003
- **timestamp**: 2026-12-05T14:47:01.594031+00:00
- **metric**: 0.228908
- **lower_is_better**: True
- **is_bug**: False
- **summary**: wd 1e-3->1e-2：val_loss 0.229（比 1e-3 差 0.12，acc 掉到 0.9434）。过度正则化。wd 轴三点：0->0.304, 1e-3->0.106, 1e-2->0.229，谷底近 1e-3。discard。
- **parent_id**: exp002
- **tags**: ['weight_decay']

## exp004
- **timestamp**: 2026-12-05T14:48:29.995657+00:00
- **metric**: 0.113315
- **lower_is_better**: True
- **is_bug**: False
- **summary**: wd 1e-3->3e-3：val_loss=0.1133，比 1e-3 差 0.007 但远好于 1e-2。wd 轴定界：0/1e-3/3e-3/1e-2 = 0.304/0.106/0.113/0.229，1e-3 近最优。discard，转 lr 轴。
- **parent_id**: exp002
- **tags**: ['weight_decay']

## exp005
- **timestamp**: 2026-12-05T14:49:45.897044+00:00
- **metric**: 0.090947
- **lower_is_better**: True
- **is_bug**: False
- **summary**: lr 1e-3->3e-4（wd 1e-3 固定）：val_loss 0.1064->0.0909（-0.0154），val_acc 0.9692。低 lr 均衡态更平滑。keep，新最佳。
- **parent_id**: exp002
- **tags**: ['lr']

## exp006
- **timestamp**: 2026-12-05T14:51:15.637900+00:00
- **metric**: 0.090221
- **lower_is_better**: True
- **is_bug**: False
- **summary**: lr 3e-4->1e-4（wd 1e-3 固定）：val_loss=0.0902 vs 0.0909，改善 0.0007 < 阈值 0.002。lr 轴趋平（1e-3/3e-4/1e-4 = 0.106/0.091/0.090）。discard 按规则回滚。
- **parent_id**: exp005
- **tags**: ['lr']

## exp007
- **timestamp**: 2026-12-05T14:52:50.702171+00:00
- **metric**: 0.122226
- **lower_is_better**: True
- **is_bug**: False
- **summary**: emb_dim 64->128：val_loss=0.1222 vs 0.0909，差 0.031。小数据(3115 docs)下更大 embedding 即使有 wd 也过拟合，且 epochs 从 636 降到 558。容量轴负结果：64 已够。discard。
- **parent_id**: exp005
- **tags**: ['capacity', 'emb_dim']

## exp008
- **timestamp**: 2026-12-05T14:54:13.916370+00:00
- **metric**: 0.091712
- **lower_is_better**: True
- **is_bug**: False
- **summary**: kernel_sizes (3,4,5)->(2,3,4,5)：val_loss=0.0917 vs 0.0909（+0.0008），val_acc 升至 0.9743 但 loss 未达阈值。bigram 通道改善 acc 不改善置信度校准。discard，实验循环结束（8/8）。
- **parent_id**: exp005
- **tags**: ['kernel_sizes', 'architecture']
