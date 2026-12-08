# 问题二第二轮实验记录

起点为 `q2/overnight-opt@739cfc2`，原始版本为 `c7cf2ba`。新分支为 `q2/round2-breakthrough`。所有点估计均为按锁定外折计算的实测结果。Rep-0 用于开发，重复划分仍使用同一批 250 种啤酒，不能充当外部验证。论文正文保持原样。

## 实验设计

- 快筛使用 Rep-0 五个外折。0% 保留原缺失，每折一次，其余三档每折使用三个相同的 MCAR 掩码。正式运行使用三个重复、十五折和五组非零掩码。
- 感官比较逐目标 RBF-SVR、六个感官块独立的树模型、带二次项的核岭、理化比值与 Full-50 凸组合。风格比较父类收缩原型、按实测通道边缘化的原型、双空间正则逻辑与校准 RBF-SVC。特征选择不读取附件 8 的重要性与预测贡献列。
- 折内交叉拟合输出用于并集风险、RAPS 和三元区间尺度的配对试验。一个啤酒在不同缺失档的观测必须处在相同的训练或校准分组。只有外折训练样本可以用于这些拟合。
- 优先检查 Full、A3 两端绝对指标；再检查健康 PDR、次要指标和校准。日志中的 KEEP 表示进入指定组合或交付，REVERT 表示只留试验凭据。效应量不能直接解释为统计显著性。
- 初赛邻近工程的代码引用了 44 个预先列名的化学指标，还包括多项式秩核、目标投影，以及预训练表格模型等组件。这里只读取实现与列名。初赛与复赛的划分和集成并不相同，不能用 0.2953 直接推断某种方法的因果收益。
- RAPS 依据 [Angelopoulos 等人的原文](https://arxiv.org/abs/2009.14193) 实现。分组 OOF、跨训练折拟合的基础预测器与非随机仪器缺失均需要单列经验覆盖，不能承诺有限样本 CV+ 保证。


## Rep-0 受控筛选

端点顺序为 Full 0%、Full 70%、A3 0%、A3 70%。仅 Full 的区间和集合试验报告前两项。逐折数据、参数与代码差异见各行压缩包。

|编号与候选|判定|指标与端点|依据|
|---|---|---|---|
|[R2-01 svr44](round2_evidence/R2-01_svr44.zip)|KEEP|core40_r2_mean，0.2760/0.2586/0.2762/0.2402|44 项化学秩特征上的逐目标 SVR 同时降低两端 MAE，并提高 Full、A3 两端 R²，纳入组合。|
|[R2-02 block44](round2_evidence/R2-02_block44.zip)|KEEP|core40_r2_mean，0.2753/0.2588/0.2751/0.2408|六个评分块使用独立的树分裂。两种图先验的端点均改善，与 SVR 做联合对照。|
|[R2-03 poly44](round2_evidence/R2-03_poly44.zip)|KEEP|core40_r2_mean，0.2731/0.2557/0.2727/0.2366|二次核岭的独立改进可重复于 A3，继续验证它与 SVR、分组树是否互补。|
|[R2-04 all50](round2_evidence/R2-04_all50.zip)|KEEP|core40_r2_mean，0.2586/0.2447/0.2582/0.2296|Core-40 保持不变，Full-50 R² 四端均增加。组合单独保护原运行分流的六项 faults 输入。|
|[R2-05 ratios](round2_evidence/R2-05_ratios.zip)|REVERT|core40_r2_mean，0.2603/0.2465/0.2619/0.2305|全头加入八项折内理化耦合后感官略好，但 A3 的 70% Top-1 回落，收益低于 44 项专家。|
|[R2-06 rankstyle](round2_evidence/R2-06_rankstyle.zip)|REVERT|style_top1_mean，0.5600/0.5120/0.5440/0.4920|单独切换双空间后 Full 的 0% 从 .520 升至 .560，但 70% 未升，A3 的 70% 略低。保留为后续路由组合的受控成分。|
|[R2-07 svc44](round2_evidence/R2-07_svc44.zip)|REVERT|style_top1_mean，0.5320/0.5253/0.5280/0.4920|校准 RBF-SVC 改善 Full，A3 的 70% 从 .4933 至 .4920；单独加入未满足两端要求。|
|[R2-08 proto_obs](round2_evidence/R2-08_proto_obs.zip)|KEEP|style_top1_mean，0.5320/0.5320/0.5320/0.5067|按实测通道取协方差子矩阵并按缺失率收缩，Full 和 A3 两端均提升，继续组合。|
|[R2-09 proto44](round2_evidence/R2-09_proto44.zip)|REVERT|style_top1_mean，0.5600/0.5440/0.5480/0.4907|记录缩小到 44 列的原型对照；高缺失处理优先保留显式区分实测与插补的候选。|
|[R2-10 exp09](round2_evidence/R2-10_exp09.zip)|REVERT|auc，0.6595/0.6504/0.6662/0.6468|按第一轮直接头的原始特征和 0.5 固定权重复跑。Full 完整谱 AUC 略降，70% 增益有限，分流不采用。|
|[R2-11 compact](round2_evidence/R2-11_compact.zip)|REVERT|auc，0.6262/0.6369/0.6372/0.6369|仅使用五项概率、连续值及排序特征的 OOF 融合虽提高部分 PR-AUC，四端 ROC-AUC 均弱于基准。|
|[R2-12 markers](round2_evidence/R2-12_markers.zip)|REVERT|auc，0.6374/0.6313/0.6358/0.6163|加入物理标记和粗类后，两种模型的端点排序回落，融合分流漏检增加。|
|[R2-13 chem](round2_evidence/R2-13_chem.zip)|REVERT|auc，0.6266/0.6221/0.6270/0.6055|增加 231 维降权谱的微小样本直接头在两端均未超过五缺陷组合。|
|[R2-14 fault_en](round2_evidence/R2-14_fault_en.zip)|KEEP|auc，0.7033/0.6833/0.6998/0.6715|五个带化学标记的 ElasticNet 概率改善四端 AUC、PR 和 Brier。新分数在 70% 的绿灯 FNR 超过 3%，保留独立操作分流。|
|[R2-15 fault_svc](round2_evidence/R2-15_fault_svc.zip)|REVERT|auc，0.6848/0.6605/0.6820/0.6488|每个啤酒只抽一份增强视图供 SVC 内部概率校准。排序改进弱于稀疏缺陷专家。|
|[R2-16 fault_svr](round2_evidence/R2-16_fault_svr.zip)|REVERT|auc，0.6680/0.6469/0.6659/0.6433|连续 SVR 的超阈概率仅由另一组训练啤酒的残差估计，排序与精度整体弱于稀疏头。|
|[R2-17 fault_en75](round2_evidence/R2-17_fault_en75.zip)|KEEP|auc，0.7059/0.6857/0.6992/0.6726|提高稀疏专家占比后 Full 两端继续改善，A3 两端仍明显高于基准，进入完整组合复核。|
|[R2-18 fault_en100](round2_evidence/R2-18_fault_en100.zip)|REVERT|auc，0.6973/0.6871/0.6964/0.6722|完全去除原始五概率后高缺失有局部增益，但 Full 完整谱低于 75% 方案。|
|[R2-19 fault_fusion](round2_evidence/R2-19_fault_fusion.zip)|REVERT|auc，0.6869/0.6754/0.6896/0.6627|在稀疏五风险的 Noisy-OR 上加入轻权化学、七粗类和五连续值直接头，组外拟合融合权重，四端弱于单用稀疏五风险。|
|[R2-20 fault_exp09](round2_evidence/R2-20_fault_exp09.zip)|REVERT|auc，0.6926/0.6707/0.6937/0.6657|把 Exp-09 的直接头与已增强的稀疏五风险融合，未得到稳定额外收益。|
|[R2-21 light](round2_evidence/R2-21_light.zip)|REVERT|auc，0.6339/0.6370/0.6445/0.6308|减小化学与粗类项的影响，仍未修复直接头的完整谱排序下降。|
|[R2-22 raps0](round2_evidence/R2-22_raps0.zip)|REVERT|mean_set_size，4.5400/4.5400|相同 66/134 划分与中点分数的零惩罚对照；50% 缺失覆盖低于 .90。|
|[R2-23 raps_mid](round2_evidence/R2-23_raps_mid.zip)|REVERT|mean_set_size，4.8800/4.7013|折内搜索 k 和惩罚、中点分数。集合缩小，但 50% 档覆盖 .892；将在强风格模型上独立复核。|
|[R2-24 raps_det](round2_evidence/R2-24_raps_det.zip)|REVERT|mean_set_size，5.3560/5.1027|确定性全质量分数满足四档覆盖，端点集合没有稳定缩小。|
|[R2-25 raps_rand](round2_evidence/R2-25_raps_rand.zip)|REVERT|mean_set_size，5.4800/5.5400|随机校准与确定性保留交叉类的 RAPS 在基线骨干上集合变大。|
|[R2-26 sd0](round2_evidence/R2-26_sd0.zip)|REVERT|width_error_spearman_core40，0.2715/0.2757|不惩罚分歧系数时宽度与误差的相关性下降，边际带加宽。|
|[R2-27 sd2](round2_evidence/R2-27_sd2.zip)|REVERT|width_error_spearman_core40，0.2746/0.2773|正则化分歧斜率缓和了恶化，独立加入仍不如双尺度。|
|[R2-28 sd1j](round2_evidence/R2-28_sd1j.zip)|REVERT|width_error_spearman_core40，0.2746/0.2773|将三元尺度混入联合尺度可缩窄联合带，但完整谱联合覆盖为 .896。|
|[R2-29 sd5j](round2_evidence/R2-29_sd5j.zip)|KEEP|width_error_spearman_core40，0.2769/0.2800|较强分歧收缩和半权联合尺度使完整谱联合宽从 4.916 至 4.595，覆盖为 .900。仅纳入下一轮组合复核。|
|[R2-30 sdjcontrol](round2_evidence/R2-30_sdjcontrol.zip)|REVERT|width_error_spearman_core40，0.2786/0.2814|只混入强度尺度也会压缩带宽，但完整谱联合覆盖降至 .892。|
|[R2-31 svr_all](round2_evidence/R2-31_svr_all.zip)|REVERT|core40_r2_mean，0.2608/0.2486/0.2603/0.2333|231 项双空间 SVR 的四端 R² 低于 44 项面板，不为此增加模型维度。|
|[R2-32 block_all](round2_evidence/R2-32_block_all.zip)|REVERT|core40_r2_mean，0.2675/0.2510/0.2666/0.2349|全谱六组树在四个端点均弱于相同树设置的 44 列组树。|
|[R2-33 svc_rank](round2_evidence/R2-33_svc_rank.zip)|REVERT|style_top1_mean，0.5240/0.5080/0.5280/0.4853|全谱秩 SVC 的 Full 和 A3 高缺失端均低于起点。|
|[R2-34 proto_diag](round2_evidence/R2-34_proto_diag.zip)|REVERT|style_top1_mean，0.5360/0.5333/0.5320/0.4880|只增强对角收缩仍让 A3 的 70% Top-1 降至 .488，观测子矩阵能更好处理这一问题。|
|[R2-35 svrblock](round2_evidence/R2-35_svrblock.zip)|KEEP|core40_r2_mean，0.2822/0.2641/0.2821/0.2440|核与分组树合用比单用任一组的 Core-40 两端更好。|
|[R2-36 dual_obs](round2_evidence/R2-36_dual_obs.zip)|KEEP|style_top1_mean，0.5400/0.5347/0.5480/0.5133|双空间与实测子矩阵原型组合让 A3 高缺失和两个完整谱都受益，继续与小面板原型比较。|
|[R2-37 hybrid](round2_evidence/R2-37_hybrid.zip)|KEEP|style_top1_mean，0.5600/0.5347/0.5480/0.5040|完整谱偏重 44 项面板，高缺失加权实测子矩阵，修复单面板原型在 A3 70% 的回落。|
|[R2-38 dual_hybrid](round2_evidence/R2-38_dual_hybrid.zip)|KEEP|style_top1_mean，0.5600/0.5360/0.5600/0.5053|双空间层次分类与双原型共用，Full、A3 的 0% Top-1 均为 .560，Top-3 和 Macro-F1 同升。|
|[R2-39 majorcache](round2_evidence/R2-39_majorcache.zip)|KEEP|style_top1_mean，0.5440/0.5333/0.5440/0.5053|三专家、扩展凸组合和风格路由的组合基准。分流沿用旧 faults 头，四档的绿灯 FNR 与参照一致。|
|[R2-40 shortcache](round2_evidence/R2-40_shortcache.zip)|KEEP|style_top1_mean，0.5600/0.5347/0.5480/0.5040|去掉二次核后，两专家骨干的 Full、A3 两端感官 R² 均高于三专家组合；风格另以双空间双原型为准。|
|[R2-41 faultanchor](round2_evidence/R2-41_faultanchor.zip)|REVERT|core40_r2_mean，0.2805/0.2631/0.2800/0.2429|只在 SVR 成员的五项缺陷加入专用浓度样条。EB 风格参考和直接风险局部上涨，但统一参考 70% PR-AUC、Full-50 R² 均低于三专家对照。|
|[R2-42 svr_soft](round2_evidence/R2-42_svr_soft.zip)|REVERT|core40_r2_mean，0.2711/0.2526/0.2710/0.2343|较平滑的 RBF 和较小 C 对四端的感官精度均无益。|
|[R2-43 svr_local](round2_evidence/R2-43_svr_local.zip)|REVERT|core40_r2_mean，0.2705/0.2576/0.2701/0.2407|较窄的核和更大 C 未改善整体四端表现，保留 C=1.5 与原核宽。|
|[R2-44 sd8j33](round2_evidence/R2-44_sd8j33.zip)|KEEP|width_error_spearman_core40，0.2769/0.2810|强正则六专家分歧加三分之一共同尺度，强骨干上四档联合覆盖合格，联合带缩窄。|
|[R2-45 sd8j20](round2_evidence/R2-45_sd8j20.zip)|REVERT|width_error_spearman_core40，0.2769/0.2810|同一折内散度模型仅混入 20% 时联合带在高缺失下较宽。|
|[R2-46 joint20](round2_evidence/R2-46_joint20.zip)|REVERT|width_error_spearman_core40，0.2773/0.2830|不加分歧的 20% 联合尺度为归因对照，最终按四档同时覆盖与宽度选取。|
|[R2-47 joint50](round2_evidence/R2-47_joint50.zip)|REVERT|width_error_spearman_core40，0.2773/0.2830|不加分歧的半权联合尺度未提供明确额外收益。|
|[R2-48 rquarter](round2_evidence/R2-48_rquarter.zip)|REVERT|mean_set_size，4.3320/4.6760|在 66/134 分组上降低预测分数位置，强骨干的 0% 和 50% 仍低于 .90。|
|[R2-49 rzero](round2_evidence/R2-49_rzero.zip)|REVERT|mean_set_size，4.6840/5.1040|保留所有交叉类的保护提高覆盖，但集合体积也明显增加。|
|[R2-50 rfifth](round2_evidence/R2-50_rfifth.zip)|KEEP|mean_set_size，4.1960/4.5600|40 个训练 ID 选惩罚、160 个保留作分位数，四档通过。继续隔离点分类温度参数。|
|[R2-51 rfifth0](round2_evidence/R2-51_rfifth0.zip)|REVERT|mean_set_size，4.3040/4.6987|在相同 40/160 分组上使用更保守边界，集合普遍变大。|
|[R2-52 rfullhalf](round2_evidence/R2-52_rfullhalf.zip)|REVERT|mean_set_size，4.8920/5.0840|全质量校准加半质量预测产生大集合，未达到压缩目标。|
|[R2-53 rraw](round2_evidence/R2-53_rraw.zip)|REVERT|mean_set_size，4.0440/4.3053|仅使用未调温风格概率的 40/160 对照，保持覆盖但平均集合较大。|
|[R2-54 rtemp0](round2_evidence/R2-54_rtemp0.zip)|REVERT|mean_set_size，3.9560/4.3800|同一 40 个 ID 独立调温，预测取零质量时相对保守。|
|[R2-55 rtempered](round2_evidence/R2-55_rtempered.zip)|KEEP|mean_set_size，3.8120/4.2867|独立调温、40/160 及 .20 边界在全部缺失档有足够覆盖，保留为较保守的预先验证对照。|
|[R2-56 rtemp35](round2_evidence/R2-56_rtemp35.zip)|KEEP|mean_set_size，3.7000/4.1773|独立调温和 .35 边界在两种已筛风格骨干均保持四档覆盖，且集合比 .20 更小，进入最终骨干配对核验。|
|[R2-57 robustblend](round2_evidence/R2-57_robustblend.zip)|KEEP|core40_r2_mean，0.2829/0.2644/0.2827/0.2443|全 50 维使用平滑 MAE 与 MSE 混合后，感官四端均升，部分缺陷排序略降。只将新损失用于 Core-40，保留其余十项的 MSE。|
|[R2-58 condblend](round2_evidence/R2-58_condblend.zip)|REVERT|core40_r2_mean，0.2821/0.2642/0.2819/0.2443|分缺失档拟合凸组合对 A3 70% 有微小帮助，完整谱 R² 轻微回落，额外分档收益不足。|
|[R2-59 aug72](round2_evidence/R2-59_aug72.zip)|REVERT|core40_r2_mean，0.2820/0.2643/0.2819/0.2449|仅向两个新专家增加 72% 遮挡训练。高缺失 MAE 略降，完整谱 R² 没有同步提高，需重复训练更多专家。|
|[R2-60 final0](round2_evidence/R2-60_final0.zip)|KEEP|core40_r2_mean，0.2822/0.2641/0.2821/0.2440|在同一五折重跑双空间混合原型、两感官专家、Full-50、五稀疏概率、三元尺度和 RAPS 的整套组合。阶段参照。|
|[R2-61 release](round2_evidence/R2-61_release.zip)|KEEP|core40_r2_mean，0.2829/0.2644/0.2827/0.2443|仅 Core-40 混合 MAE 损失，十项排除维保持原目标。缺陷排序保持，感官两端进一步改善。|
|[R2-62 redge20](round2_evidence/R2-62_redge20.zip)|REVERT|mean_set_size，3.4360/4.1227|最终风格骨干上 70% 覆盖 .9013；保留为无高缺失保护的配对参考。|
|[R2-63 redge10](round2_evidence/R2-63_redge10.zip)|KEEP|mean_set_size，3.4360/4.2027|固定折内已选惩罚和分位数，仅在 70% 档减小交叉类的预测分数位置。额外 .080 个类别使覆盖增至 .9053。|
|[R2-64 redge0](round2_evidence/R2-64_redge0.zip)|REVERT|mean_set_size，3.4360/4.2773|70% 进一步扩集到 4.277 只比 .10 边界多 .0013 覆盖，保留折中规则。|
|[R2-65 innergraph](round2_evidence/R2-65_innergraph.zip)|KEEP|core40_r2_mean，0.2829/0.2644/0.2828/0.2446|A3 的五个内折在各自 160 款训练酒上重算相关图，所有内折独立选 Copula 收缩强度。较旧内折 A3 的风险 AUC 小幅下降，如实保留更严格的校准条件。|
|[R2-66 crosspost](round2_evidence/R2-66_crosspost.zip)|KEEP|core40_r2_mean，0.2829/0.2644/0.2827/0.2443|在内层留出啤酒上使用交叉拟合的感官后校正及温度，完整谱点预测保持，区间校准不再使用该行的后校正训练标签。|
|[R2-67 nested](round2_evidence/R2-67_nested.zip)|KEEP|core40_r2_mean，0.2829/0.2644/0.2828/0.2446|组合两项内折隔离措施，A3 在两端仍超过第一轮对照，进入正式 15 折。最后仅叠加已配对验证的 70% RAPS 边界。|
## 正式复验前锁定的判据

正式主实验从本地提交 `d108e18` 的数值代码启动。后续提交中的单测、对照脚本及文档不参与已启动的拟合。Rep-1/2 的留出标签不用于改权重、改变 α 或试探新超参。三元尺度采用分歧惩罚 0.8 与联合尺度混合 0.33，RAPS 采用 40/160 分组及 0.20/0.10 的常规/高缺失边界。缺陷排序固定使用 45% 稀疏五风险，操作分流保持独立。

四档风格覆盖、Core-40 边际覆盖和联合覆盖分别核验。如果某项新校准在全量结果中低于 90%，在候选记录中标出，按整个任务退回同一骨干上已冻结的第一轮校准方法，并保留对照结果。不得根据失手档位在 15 折标签上重新调惩罚、混合权重或分位数。若参照也不能全部达标，报告实际失手档位。

