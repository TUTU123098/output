"""
run_with_utils.py  —  各模型调用示例
选择对应你模型的代码块，其余注释掉即可。
"""

import torch
from rdkit import Chem
from output_utils import save_results


# ================================================================
# ① 1D SMILES 直出
#    适用：TGM-DLM / Lang2Mol-Diff / MolT5 / BioT5 / MolGPT /
#          SmilesFormer / TamGen / GP-MoLFormer / REINVENT4 /
#          GEGL / VNFlow / MMCD / SynCoGen / 3DSMILES-GPT
# ================================================================
# smiles_list = ["CCO", "c1ccccc1", ...]   # 替换为你的输出
# save_results(
#     smiles_list,
#     data_type="smiles",
#     output_path="results.csv",
#     model_name="TGM-DLM",       # 改成对应模型名
# )


# ================================================================
# ② 2D Chem.Mol 对象
#    适用：MoFlow / GraphDF / MiCaM / MoLeR / hgraph2graph /
#          STGG+ / SubgDiff / GFlowNet-3D / TacoGFN / Twigs /
#          Pocket2Mol（逐原子生成后得到 Mol 对象）
# ================================================================
graphs = torch.load("generated_graphs.pt")

mol_list = []
skipped = 0
for g in graphs:
    item = g[0] if isinstance(g, list) and len(g) == 1 else g
    if isinstance(item, Chem.Mol):
        mol_list.append(item)
    else:
        skipped += 1

if skipped:
    print(f"[WARN] 已跳过 {skipped} 个非 Mol 条目")

save_results(
    mol_list,
    data_type="mol",
    output_path="results.csv",
    model_name="GraphDF",
)


# ================================================================
# ③ PyG Data 对象（one-hot 节点/边特征）
#    适用：DiGress / GraphDiT / GraphARM
# ================================================================
# ATOM_DECODER = ['C', 'N', 'O', 'F', 'S', 'Cl', 'Br', 'I']   # 改成你训练时的原子表
# BOND_DECODER = [
#     Chem.BondType.SINGLE,
#     Chem.BondType.DOUBLE,
#     Chem.BondType.TRIPLE,
#     Chem.BondType.AROMATIC,
# ]
#
# pyg_data_list = torch.load("generated_mols.pt")   # list of PyG Data
#
# save_results(
#     [(d, ATOM_DECODER, BOND_DECODER) for d in pyg_data_list],
#     data_type="pyg",
#     output_path="results.csv",
#     model_name="DiGress",
# )


# ================================================================
# ④ 3D 纯坐标输出（无键信息，自动推断键）
#    适用：TargetDiff / DiffSBDD / HierDiff / megalodon
# ================================================================
# raw = torch.load("generated_3d.pt")
# # 假设每条是 {"atom_types": [...], "positions": tensor(N,3)}
# xyz_list = [
#     {
#         "atom_types": r["atom_types"],          # list of str，如 ['C','N','O',...]
#         "coords":     r["positions"].tolist(),   # list of [x, y, z]
#     }
#     for r in raw
# ]
#
# save_results(
#     xyz_list,
#     data_type="xyz",
#     output_path="results.csv",
#     model_name="TargetDiff",
# )


# ================================================================
# ⑤ .sdf 文件路径列表
#    适用：DiffSBDD / HierDiff 等直接输出 .sdf 的模型
# ================================================================
# import glob
# sdf_files = sorted(glob.glob("outputs/*.sdf"))
#
# save_results(
#     sdf_files,
#     data_type="molfile",
#     output_path="results.csv",
#     model_name="DiffSBDD",
# )
#Pocket2Mol：它是逐原子自回归生成，原始输出是原子坐标+类型的中间结构，需要你先手动用 RDKit 组装成 Chem.Mol 对象，再传 data_type="mol"。
#VNFlow：GitHub 仓库文档对输出格式描述不够明确，建议运行后 print(type(output[0])) 确认是 str 还是 Chem.Mol，再选 data_type。
#megalodon：官方代码支持直接输出 .sdf，此时用 data_type="molfile"；若输出原始坐标张量则用 data_type="xyz"。
#3DSMILES-GPT：坐标标注 |0.1,0.2,...| 由 strip_3dsmiles() 自动剥离，无需额外处理，直接 data_type="smiles"。
#DiffSBDD / HierDiff：既可以输出 .sdf 文件列表（"molfile"），也可以输出原始坐标（"xyz"），两种方式脚本都支持。
