import re
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem

# ============================================================
# output_utils.py  —  统一分子输出转 SMILES 工具
#
# 支持的 data_type:
#   "smiles"   — SMILES 字符串（含 3DSMILES-GPT 格式，自动剥离坐标）
#   "mol"      — RDKit Chem.Mol 对象（2D 或 3D 均可）
#   "graph"    — 自定义 dict {"nodes": [...], "edges": [(i,j,BondType),...]}
#   "molfile"  — .mol/.sdf 文件路径 / Chem.Mol / 含 bonds 的坐标 dict
#   "pyg"      — PyG Data 对象（DiGress / GraphDiT / GraphARM）
#                item 格式：(data, atom_decoder, bond_decoder)
#   "xyz"      — 无键信息的 3D 输出（TargetDiff / DiffSBDD / HierDiff）
#                item 格式：{"atom_types": [...], "coords": [[x,y,z],...]}
#                或         (atom_types_list, coords_list)
# ============================================================


# ──────────────────────────────────────────────────────────────
# 1D — SMILES
# ──────────────────────────────────────────────────────────────

def strip_3dsmiles(s):
    """
    3DSMILES-GPT 格式含坐标标注，如 [C@@H](F)(Cl)|0.1,0.2,0.3|...
    剥离坐标部分，还原为标准 SMILES。
    对普通 SMILES 无影响。
    """
    return re.sub(r'\|[-\d.,;]+\|', '', s).strip()


def canonicalize_smiles(smiles):
    """SMILES 字符串 → canonical SMILES"""
    try:
        s = strip_3dsmiles(smiles)
        mol = Chem.MolFromSmiles(s)
        if mol:
            return Chem.MolToSmiles(mol)
    except Exception:
        pass
    return None


# ──────────────────────────────────────────────────────────────
# 2D — Mol 对象
# ──────────────────────────────────────────────────────────────

def mol_to_smiles(mol):
    """
    RDKit Chem.Mol 对象（2D 或含 3D 坐标）→ canonical SMILES。
    自动去除显式氢原子。
    适用模型：MoFlow / GraphDF / MiCaM / MoLeR / Pocket2Mol /
              hgraph2graph / STGG+ / SubgDiff / GFlowNet-3D 等。
    """
    try:
        mol = Chem.RemoveHs(mol)
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


# ──────────────────────────────────────────────────────────────
# 2D — 自定义 graph dict
# ──────────────────────────────────────────────────────────────

def graph_to_smiles(graph):
    """
    自定义图结构 dict → SMILES。
    graph["nodes"]: list of int（原子序数）或 str（原子符号）
    graph["edges"]: list of (i, j, Chem.BondType)
    """
    try:
        mol = Chem.RWMol()
        for atom in graph["nodes"]:
            if isinstance(atom, str):
                mol.AddAtom(Chem.Atom(atom))
            else:
                mol.AddAtom(Chem.Atom(int(atom)))
        for i, j, bond in graph["edges"]:
            mol.AddBond(int(i), int(j), bond)
        mol = mol.GetMol()
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


# ──────────────────────────────────────────────────────────────
# 2D — PyG Data 对象
# ──────────────────────────────────────────────────────────────

def pyg_to_smiles(data, atom_decoder, bond_decoder):
    """
    PyG Data 对象 → SMILES。
    适用模型：DiGress / GraphDiT / GraphARM。

    参数：
        data         : torch_geometric.data.Data
                         data.x          [N, atom_dim]  节点特征（one-hot）
                         data.edge_index [2, E]         COO 格式
                         data.edge_attr  [E, bond_dim]  键类型（one-hot）
        atom_decoder : list of str，如 ['C','N','O','F','S','Cl','Br','I']
        bond_decoder : list of Chem.BondType，如
                       [Chem.BondType.SINGLE, DOUBLE, TRIPLE, AROMATIC]
    """
    try:
        mol = Chem.RWMol()

        # 添加原子
        for i in range(data.x.size(0)):
            atom_idx = data.x[i].argmax().item()
            mol.AddAtom(Chem.Atom(atom_decoder[atom_idx]))

        # 添加键（COO 格式，跳过重复的反向边）
        seen = set()
        for k in range(data.edge_index.size(1)):
            i = int(data.edge_index[0, k])
            j = int(data.edge_index[1, k])
            if i >= j or (i, j) in seen:
                continue
            seen.add((i, j))
            bond_idx = data.edge_attr[k].argmax().item()
            mol.AddBond(i, j, bond_decoder[bond_idx])

        Chem.SanitizeMol(mol.GetMol())
        return Chem.MolToSmiles(mol.GetMol())
    except Exception:
        return None


# ──────────────────────────────────────────────────────────────
# 3D — .mol / .sdf 文件路径 或 含 bonds 的坐标 dict
# ──────────────────────────────────────────────────────────────

def _coords_dict_to_smiles(d):
    """
    含键信息的坐标 dict → SMILES。
    d = {
        "atoms":  ["C", "O", ...] 或原子序数 int 列表,
        "coords": [[x, y, z], ...],
        "bonds":  [(i, j, order), ...]   order: 1/2/3 或 Chem.BondType
    }
    """
    bond_type_map = {
        1: Chem.BondType.SINGLE,
        2: Chem.BondType.DOUBLE,
        3: Chem.BondType.TRIPLE,
    }
    try:
        mol = Chem.RWMol()
        conf = Chem.Conformer(len(d["atoms"]))
        for idx, atom in enumerate(d["atoms"]):
            mol.AddAtom(Chem.Atom(atom) if isinstance(atom, str) else Chem.Atom(int(atom)))
            x, y, z = d["coords"][idx]
            conf.SetAtomPosition(idx, (float(x), float(y), float(z)))
        for i, j, order in d["bonds"]:
            bt = order if isinstance(order, Chem.BondType) else bond_type_map.get(order, Chem.BondType.SINGLE)
            mol.AddBond(int(i), int(j), bt)
        mol.AddConformer(conf)
        mol = mol.GetMol()
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(Chem.RemoveHs(mol))
    except Exception:
        return None


def molfile_to_smiles(source):
    """
    3D 输出统一入口，支持：
      - str         → .mol 或 .sdf 文件路径
      - Chem.Mol    → 含 3D 坐标的 Mol 对象
      - dict        → {"atoms", "coords", "bonds"} 含键信息坐标 dict
    """
    try:
        if isinstance(source, str):
            if source.endswith(".sdf"):
                suppl = Chem.SDMolSupplier(source, removeHs=False)
                mol = next((m for m in suppl if m is not None), None)
            else:
                mol = Chem.MolFromMolFile(source, removeHs=False)
            if mol:
                return Chem.MolToSmiles(Chem.RemoveHs(mol))
        elif isinstance(source, Chem.Mol):
            return mol_to_smiles(source)
        elif isinstance(source, dict) and "atoms" in source:
            return _coords_dict_to_smiles(source)
    except Exception:
        pass
    return None


# ──────────────────────────────────────────────────────────────
# 3D — 纯坐标输出（无键信息，自动推断）
# ──────────────────────────────────────────────────────────────

def xyz_to_smiles(atom_types, coords):
    """
    无键信息的 3D 生成输出 → SMILES（自动推断键）。
    适用模型：TargetDiff / DiffSBDD / HierDiff / megalodon。

    参数：
        atom_types : list of str，如 ['C','N','O',...]
                     或 list of int（原子序数）
        coords     : list/array of [x, y, z]，单位 Å
    """
    try:
        mol = Chem.RWMol()
        conf = Chem.Conformer(len(atom_types))
        for idx, a in enumerate(atom_types):
            mol.AddAtom(Chem.Atom(a) if isinstance(a, str) else Chem.Atom(int(a)))
            conf.SetAtomPosition(idx, (float(coords[idx][0]),
                                       float(coords[idx][1]),
                                       float(coords[idx][2])))
        mol.AddConformer(conf)
        mol = mol.GetMol()

        # 优先使用 rdDetermineBonds（RDKit >= 2022.09，精度更高）
        try:
            from rdkit.Chem import rdDetermineBonds
            rdDetermineBonds.DetermineConnectivity(mol)
            rdDetermineBonds.DetermineBondOrders(mol, charge=0)
        except (ImportError, Exception):
            # 旧版 RDKit fallback
            AllChem.DetermineConnectivity(mol)

        mol = Chem.RWMol(mol)
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(Chem.RemoveHs(mol.GetMol()))
    except Exception:
        return None


# ──────────────────────────────────────────────────────────────
# 核心函数
# ──────────────────────────────────────────────────────────────

def save_results(data, data_type, output_path, model_name="unknown"):
    """
    将任意格式的生成结果统一转为 canonical SMILES 并保存为 CSV。

    参数：
        data        : list，元素格式取决于 data_type（见下）
        data_type   : str，支持以下值：
                        "smiles"  — str（含 3DSMILES-GPT 格式）
                        "mol"     — Chem.Mol
                        "graph"   — dict {"nodes", "edges"}
                        "molfile" — str 路径 / Chem.Mol / dict {"atoms","coords","bonds"}
                        "pyg"     — tuple (Data, atom_decoder, bond_decoder)
                        "xyz"     — dict {"atom_types", "coords"}
                                    或 tuple (atom_types, coords)
        output_path : str，输出 CSV 路径
        model_name  : str，写入 source_model 列，便于多模型对比

    输出 CSV 列：
        id, smiles, valid, source_model
    """
    results = []

    for i, item in enumerate(data):

        # ── 1D ──
        if data_type == "smiles":
            canon = canonicalize_smiles(item)

        # ── 2D Mol ──
        elif data_type == "mol":
            canon = mol_to_smiles(item)

        # ── 2D 自定义 graph dict ──
        elif data_type == "graph":
            canon = graph_to_smiles(item)

        # ── 3D 文件路径 / Mol / 含键坐标 dict ──
        elif data_type == "molfile":
            canon = molfile_to_smiles(item)

        # ── 2D PyG Data（DiGress / GraphDiT / GraphARM）──
        elif data_type == "pyg":
            # item = (data, atom_decoder, bond_decoder)
            canon = pyg_to_smiles(*item)

        # ── 3D 纯坐标（TargetDiff / DiffSBDD / HierDiff）──
        elif data_type == "xyz":
            if isinstance(item, dict):
                canon = xyz_to_smiles(item["atom_types"], item["coords"])
            else:
                # tuple (atom_types, coords)
                canon = xyz_to_smiles(item[0], item[1])

        else:
            raise ValueError(f"Unsupported data_type: '{data_type}'. "
                             f"Choose from: smiles, mol, graph, molfile, pyg, xyz")

        valid = canon is not None
        results.append({
            "id":           i,
            "smiles":       canon if valid else "INVALID",
            "valid":        int(valid),
            "source_model": model_name,
        })

    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False)

    total       = len(df)
    valid_count = int(df["valid"].sum())
    print(f"[INFO] {model_name} | saved {total} molecules → {output_path}"
          f"  (valid: {valid_count}/{total}, "
          f"validity: {valid_count/total*100:.1f}%)")
    return df