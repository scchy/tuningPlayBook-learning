
## exp000
- **timestamp**: 2026-12-06T02:01:48.386193+00:00
- **metric**: 0.291778
- **lower_is_better**: True
- **is_bug**: False
- **summary**: TextCNN+Adam(1e-3) 基线：val_loss 0.2918，643ep/60s。曲线诊断=病态过拟合（best 0.1069@ep71 后持续上升，末段+0.19），协议动作=加正则。类均衡4分类，35%文档截断@256。
- **tags**: ['baseline', 'textcnn']

## exp001
- **timestamp**: 2026-12-06T02:03:12.194207+00:00
- **metric**: 0.107711
- **lower_is_better**: True
- **is_bug**: False
- **summary**: wd 0->1e-3：0.2918->0.1077（-0.184，KEEP）。病态过拟合的尾部爬升被消除，末段-best 收敛到 ~0，正则化方向确认。复现 run1 的最大收益轴。
- **parent_id**: exp000
- **tags**: ['weight_decay']

## exp002
- **timestamp**: 2026-12-06T02:04:56.905082+00:00
- **metric**: 0.092497
- **lower_is_better**: True
- **is_bug**: False
- **summary**: lr 1e-3->3e-4（wd 1e-3 不变）：0.1077->0.0925（-0.015，KEEP），acc 升至 0.9666。正则到位后降 lr 使均衡态更平滑。与 run1 同配置 0.0909 差 0.0015≈噪声地板，跨运行复现一致。
- **parent_id**: exp001
- **tags**: ['lr']

## exp003
- **timestamp**: 2026-12-06T02:07:17.029633+00:00
- **metric**: 0.125104
- **lower_is_better**: True
- **is_bug**: False
- **summary**: label_smoothing 0->0.05：0.0925->0.1251（+0.033，DISCARD）。acc 反升至 0.9692 但 loss 恶化——LS 封顶置信度~0.96，在未平滑 val CE 记分下缴校准税。教训：记分指标为 unsmoothed CE 时 LS 与记分规则相悖，该轴放弃。
- **parent_id**: exp002
- **tags**: ['label_smoothing', 'calibration']

## exp004
- **timestamp**: 2026-12-06T02:08:52.864721+00:00
- **metric**: 0.089996
- **lower_is_better**: True
- **is_bug**: False
- **summary**: lr schedule constant->cosine-to-zero（墙钟锚定，peak 3e-4）：0.0925->0.0900（-0.0025，KEEP，贴阈值）。acc 升至 0.9692。末值口径下用退火把最终模型推向近最优，不切换 best-checkpoint 口径（EN-6）。
- **parent_id**: exp002
- **tags**: ['lr_schedule', 'cosine']

## exp005
- **timestamp**: 2026-12-06T02:11:57.371035+00:00
- **metric**: 0.165999
- **lower_is_better**: True
- **is_bug**: False
- **summary**: 退火地平线 100%->20% 预算：0.0900->0.1660（+0.076，DISCARD）。冻结机制本身生效（ep135 后 val_loss 完全不变），但有效 lr 积分不足：甜点需~118 个满 lr epoch，20% 地平线只等效~64 个，冻结在欠训练点。教训：甜点是 epoch 计的，压缩退火须保有效 lr 积分。
- **parent_id**: exp004
- **tags**: ['lr_schedule', 'cosine', 'anneal_horizon']

## exp006
- **timestamp**: 2026-12-06T02:14:13.405947+00:00
- **metric**: 0.094617
- **lower_is_better**: True
- **is_bug**: False
- **summary**: 退火地平线 0.2->0.4：0.0946（+0.005，DISCARD）。有效 lr 积分足够但冻结点(ep258)晚于甜点(ep118)，下降沿 lr 仍助推记忆化爬升（0.086->0.095）。两轮定界：过早冻结=欠训练，过晚冻结=过甜点，甜点窗口极窄。
- **parent_id**: exp004
- **tags**: ['lr_schedule', 'cosine', 'anneal_horizon']

## exp007
- **timestamp**: 2026-12-06T02:16:53.093742+00:00
- **metric**: 0.082446
- **lower_is_better**: True
- **is_bug**: False
- **summary**: 硬冻结：满lr至18%预算后一步置0：0.0900->0.0824（-0.0075，KEEP），acc 0.9794 全轮最高。瞬时冻结避开 exp006 证明有害的退火下降沿，精确停在甜点（ep~116）。curve_diagnosis 对饱和/回升曲线的 sanctioned 动作=减少步数；末值口径不切换。代价：预算后82%空转+甜点尖锐带来的复现方差待 AD-1 刻画。
- **parent_id**: exp004
- **tags**: ['lr_schedule', 'freeze', 'early_stop_via_schedule']

## exp008
- **timestamp**: 2026-12-06T02:18:16.082130+00:00
- **metric**: 0.091941
- **lower_is_better**: True
- **is_bug**: False
- **summary**: 复合(AD-5)：emb wd x3(3e-3)+freeze 0.18->0.22：0.0919（+0.0095，DISCARD）。加重 embedding 收缩并未产生更深甜点，反而整体抬升 val 水平——run1 全局 wd 3e-3 的负结果在本参数组分离版下复现，说明 1e-3 附近已是该轴最优，甜点深度不可由 emb-wd 改善。回滚 exp007。
- **parent_id**: exp007
- **tags**: ['weight_decay', 'param_groups', 'compound', 'emb_wd']
