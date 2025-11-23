# gc_cleanup_unified_lmt.py
from __future__ import annotations
from pathlib import Path
from typing import Tuple, List, Dict, Optional

import numpy as np
import itk, networkx as nx
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.filters import frangi, gaussian
from skimage import img_as_float32
from scipy.ndimage import maximum_filter
import maxflow

def _ensure_nii_gz_path(p: str | Path) -> Path:
    p = Path(p)
    suff = "".join(p.suffixes).lower()
    if suff == ".nii.gz": return p
    if suff == ".nii":    return p.with_suffix(".nii.gz")
    return p.with_suffix(".nii.gz")

def make_M0_from_prob(P_prob_path, ref_like_path, out_path,
                      t_hi=0.65, t_lo=0.40) -> Path:
    # 1) load prob and ref header
    P_img = itk.imread(str(P_prob_path), itk.F)
    ref   = itk.imread(str(ref_like_path))

    # 2) hysteresis binarization only
    P = np.clip(itk.array_from_image(P_img).astype(np.float32), 0.0, 1.0)
    strong = P >= float(t_hi)
    weak   = P >= float(t_lo)
    M = ndi.binary_propagation(strong, mask=weak)

    if not M.any():
        print("[warn] make_M0_from_prob: M0 is empty after hysteresis (no postproc applied).")

    # 3) save with ref geometry (no morphology / no CC filtering)
    M0_uc = itk.GetImageFromArray(M.astype(np.uint8))
    M0_uc.CopyInformation(ref)
    out_path = _ensure_nii_gz_path(out_path)
    safe_itk_write(M0_uc, out_path)
    return out_path

# ====================== 基本ユーティリティ ======================
def _to_uc_bool(img_uc: itk.Image) -> np.ndarray:
    arr = itk.array_from_image(img_uc)
    if arr.dtype != np.uint8: arr = arr.astype(np.uint8)
    return (arr > 0).astype(np.bool_)

def _itk_from_bool(arr_bool: np.ndarray, ref: itk.Image) -> itk.Image:
    out = itk.GetImageFromArray(arr_bool.astype(np.uint8))
    out.CopyInformation(ref)
    return out

def binary_morph(arr_bool: np.ndarray, radius_vox: int, op: str) -> np.ndarray:
    se = itk.FlatStructuringElement[3].Ball(int(radius_vox))
    img = itk.GetImageFromArray(arr_bool.astype(np.uint8))
    if op == "dilate":
        img2 = itk.binary_dilate_image_filter(img, kernel=se, foreground_value=1, background_value=0)
    elif op == "erode":
        img2 = itk.binary_erode_image_filter(img, kernel=se, foreground_value=1, background_value=0)
    elif op == "close":
        img2 = itk.binary_morphological_closing_image_filter(img, kernel=se, foreground_value=1, safe_border=True)
    elif op == "open":
        img2 = itk.binary_morphological_opening_image_filter(img, kernel=se, foreground_value=1)
    else:
        raise ValueError(op)
    return itk.array_from_image(img2).astype(bool)

def hard_bg_ring_mm(M0_bool: np.ndarray, roi_bool: np.ndarray, ref_img: itk.Image,
                    shell_mm: float, base_dilate_vox: int) -> np.ndarray:
    spacing = np.array(ref_img.GetSpacing(), float)
    sampling = (spacing[2], spacing[1], spacing[0])  # (z,y,x)
    roi = np.logical_and(roi_bool, True)
    dist_out = ndi.distance_transform_edt(~M0_bool, sampling=sampling)
    bg = (dist_out > 0) & (dist_out <= float(shell_mm)) & roi
    return bg.astype(bool)

def normalize_local_max(arr: np.ndarray, win: int = 7, eps: float = 1e-6) -> np.ndarray:
    locmax = maximum_filter(arr, size=int(win), mode="nearest")
    return np.clip(arr / (locmax + eps), 0.0, 1.0).astype(np.float32)

# ====================== cleanup 由来の中心線処理 ======================
def safe_itk_write(img: itk.Image, out_path: str | Path, gzip: bool | None = None):
    p = Path(out_path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    exts = "".join(p.suffixes).lower()
    if exts not in (".nii", ".nii.gz"): p = p.with_suffix(".nii.gz")
    if gzip is True and "".join(p.suffixes).lower() != ".nii.gz": p = p.with_suffix(".nii.gz")
    if gzip is False and "".join(p.suffixes).lower() == ".nii.gz": p = p.with_name(p.stem).with_suffix(".nii")
    tmp = p.with_name(f"__tmp__{p.name}")
    try:
        itk.imwrite(img, str(tmp))
        if p.exists():
            try: p.unlink()
            except PermissionError as e:
                raise RuntimeError(f"Cannot overwrite {p}. Close viewer that locks it.") from e
        tmp.replace(p); print(f"[saved] {p}"); return p
    finally:
        if tmp.exists():
            try: tmp.unlink()
            except: pass

import itk
import numpy as np

def skeletonize_iso_sitk(in_mask_path: str,
                         iso_spacing: float = 0.4,
                         threshold: float | None = None,
                         pre_radius: int = 2) -> itk.Image:
    """
    spacingの異方性を補正してから3Dスケルトン化。
    - iso_spacing: resample先の等方spacing(mm)
    - pre_radius: その後のモルフォロジカル操作半径（等方系で解釈）
    """
    # --- load and threshold ---
    img = itk.imread(in_mask_path, itk.F)
    lower = 1e-6 if threshold is None else threshold
    mask = itk.binary_threshold_image_filter(img,
        lower_threshold=lower, upper_threshold=float('inf'),
        inside_value=1, outside_value=0).astype(itk.UC)

    # --- resample to isotropic spacing ---
    orig_spacing = np.array(img.GetSpacing(), float)
    orig_size = np.array(mask.GetLargestPossibleRegion().GetSize(), int)
    new_spacing = np.array([iso_spacing]*3, float)
    new_size = np.rint(orig_spacing / new_spacing * orig_size).astype(int)

    Resample = itk.ResampleImageFilter.New(Input=mask)
    Resample.SetOutputSpacing(tuple(new_spacing))
    Resample.SetSize(tuple(new_size))
    Resample.SetOutputOrigin(mask.GetOrigin())
    Resample.SetOutputDirection(mask.GetDirection())
    Resample.SetInterpolator(itk.NearestNeighborInterpolateImageFunction.New(mask))
    Resample.Update()
    mask_iso = Resample.GetOutput()

    # --- morphological preproc in isotropic space ---
    se = itk.FlatStructuringElement[3].Ball(pre_radius)
    mask_iso = itk.binary_dilate_image_filter(mask_iso, kernel=se,
                                              foreground_value=1, background_value=0)
    mask_iso = itk.binary_morphological_closing_image_filter(mask_iso, kernel=se,
                                              foreground_value=1, safe_border=True)

    # --- thinning ---
    thin = itk.BinaryThinningImageFilter3D.New(Input=mask_iso)
    thin.Update()
    skel_iso = thin.GetOutput()

    # --- resample back to original spacing ---
    ResampleBack = itk.ResampleImageFilter.New(Input=skel_iso)
    ResampleBack.SetOutputSpacing(tuple(orig_spacing))
    ResampleBack.SetSize(tuple(orig_size))
    ResampleBack.SetOutputOrigin(img.GetOrigin())
    ResampleBack.SetOutputDirection(img.GetDirection())
    ResampleBack.SetInterpolator(itk.NearestNeighborInterpolateImageFunction.New(skel_iso))
    ResampleBack.Update()
    skel_back = ResampleBack.GetOutput()

    return skel_back


def _neighbor_offsets(connectivity: int) -> np.ndarray:
    if connectivity not in (6,18,26): raise ValueError
    offs=[]
    for dz in (-1,0,1):
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                if dz==dy==dx==0: continue
                L1=abs(dz)+abs(dy)+abs(dx); Linf=max(abs(dz),abs(dy),abs(dx))
                if connectivity==6 and L1==1: offs.append((dz,dy,dx))
                elif connectivity==18 and (L1==1 or L1==2): offs.append((dz,dy,dx))
                elif connectivity==26 and Linf==1: offs.append((dz,dy,dx))
    return np.asarray(offs, dtype=np.int8)

def skel_to_graph(itk_skel, connectivity_graph: int = 26):
    skel = itk.array_from_image(itk_skel).astype(bool)
    if not skel.any():
        return nx.Graph(), np.empty((0,3), np.int32)
    coords = np.stack(np.nonzero(skel), axis=1).astype(np.int32)  # (z,y,x)
    G = nx.Graph()
    for i,(z,y,x) in enumerate(coords): G.add_node(i, pos=(int(z),int(y),int(x)))
    offs = _neighbor_offsets(connectivity_graph)
    index = {tuple(c): i for i,c in enumerate(map(tuple, coords))}
    for i,p in enumerate(coords):
        for dz,dy,dx in offs:
            nb = (int(p[0]+dz), int(p[1]+dy), int(p[2]+dx))
            j = index.get(nb, None)
            if j is not None and i < j: G.add_edge(i,j)
    return G, coords

def edt_inside_mm_from_binary_uc(binary_img_uc: itk.Image):
    f = itk.SignedMaurerDistanceMapImageFilter.New(Input=binary_img_uc, InsideIsPositive=True,
                                                   SquaredDistance=False, UseImageSpacing=True)
    f.Update(); return f.GetOutput()

def prune_loops_by_cycle_basis(G, coords, edt_arr, spacing,
                               L_min_mm=3.0, R_min_mm=0.8,
                               diag_penalty=1.0, angle_penalty=0.5,
                               protect_edges: set[tuple[int,int]] = frozenset()):
    H = G.copy()
    cycles = nx.cycle_basis(H)

    def edge_len_mm(a,b):
        # coords: (z,y,x), spacing: (sx,sy,sz)  -> 物理距離
        dz = (coords[a][0]-coords[b][0])*spacing[2]
        dy = (coords[a][1]-coords[b][1])*spacing[1]
        dx = (coords[a][2]-coords[b][2])*spacing[0]
        return float(np.sqrt(dx*dx+dy*dy+dz*dz))

    def tangent_at(n, exclude=None):
        nb = [m for m in H.neighbors(n) if m!=exclude]
        if not nb: return None
        p0 = coords[n].astype(np.float32)
        P = np.stack([(coords[m].astype(np.float32)-p0)*
                      np.array([spacing[2],spacing[1],spacing[0]],np.float32) for m in nb],0)
        try: _,_,Vt=np.linalg.svd(P, full_matrices=False); t=Vt[0]
        except: return None
        nrm=np.linalg.norm(t);  return (t/nrm).astype(np.float32) if nrm>1e-12 else None

    for cyc in cycles:
        L = sum(edge_len_mm(cyc[i], cyc[(i+1)%len(cyc)]) for i in range(len(cyc)))
        if L < L_min_mm:
            best_e, best_c = None, +np.inf
            for i in range(len(cyc)):
                a,b = cyc[i], cyc[(i+1)%len(cyc)]
                if (min(a,b),max(a,b)) in protect_edges:  # ← LMT保護
                    continue
                # 細い・斜め・向き不整を優先的に切る
                rmean = 0.5*(float(edt_arr[tuple(coords[a])])+float(edt_arr[tuple(coords[b])]))
                thin = rmean
                step = int(np.abs(coords[a]-coords[b]).sum())
                diag = diag_penalty * (1 if step>=2 else 0)
                axis = (coords[b].astype(np.float32)-coords[a].astype(np.float32)) * \
                       np.array([spacing[2],spacing[1],spacing[0]],np.float32)
                nrm = float(np.linalg.norm(axis))
                ang = 0.0
                if nrm>1e-12:
                    axis/=nrm
                    tu=tangent_at(a, exclude=b); tv=tangent_at(b, exclude=a)
                    if tu is not None and tv is not None:
                        ang = angle_penalty*0.5*(abs(float(np.dot(tu,axis)))+abs(float(np.dot(tv,axis))))
                cost = thin + diag + ang
                if cost < best_c: best_c, best_e = cost, (a,b)
            if best_e is not None and H.has_edge(*best_e): H.remove_edge(*best_e)
    return H

def contract_degree2_paths(G: nx.Graph, coords: np.ndarray, spacing):
    deg = dict(G.degree()); key_nodes={n for n,d in deg.items() if d!=2}
    H = nx.Graph(); edge_paths={}; visited=set()

    def edge_len(a,b):
        dz=(coords[a][0]-coords[b][0])*spacing[2]
        dy=(coords[a][1]-coords[b][1])*spacing[1]
        dx=(coords[a][2]-coords[b][2])*spacing[0]
        return float(np.sqrt(dx*dx+dy*dy+dz*dz))

    for u in key_nodes: H.add_node(u)
    for u in key_nodes:
        for v in G.neighbors(u):
            if (u,v) in visited or (v,u) in visited: continue
            path=[u,v]; prev=u; cur=v
            while cur not in key_nodes:
                nbr=[w for w in G.neighbors(cur) if w!=prev]
                if not nbr: break
                nxt=nbr[0]; path.append(nxt); prev,cur=cur,nxt
            if len(path)>=2:
                a,b = path[0], path[-1]
                if a==b: continue
                A,B=(a,b) if a<b else (b,a)
                visited.add((A,B)); visited.add((B,A))
                L=0.0
                for i in range(len(path)-1): L+=edge_len(path[i],path[i+1])
                H.add_node(A); H.add_node(B); H.add_edge(A,B,length_mm=L,path=path)
                edge_paths[(A,B)]=path
    return H, edge_paths

def keep_topk_components_binary(opened_bin_img_uc: itk.Image, keep_top_k: int = 2) -> np.ndarray:
    """
    入力: UC 3D バイナリ（0/1）
    出力: 上位K連結成分のみを1にした numpy uint8 配列
    """
    # 1) Connected Components (出力は環境によって UL になりがち)
    cc = itk.ConnectedComponentImageFilter.New(Input=opened_bin_img_uc)
    cc.Update()
    lab = cc.GetOutput()  # ここが UL の可能性

    # 2) UL -> US にキャスト（Relabel が受け付ける型に揃える）
    dim = lab.GetImageDimension()
    USImage = itk.Image[itk.US, dim]
    CastFilter = itk.CastImageFilter[type(lab), USImage]
    cast = CastFilter.New(Input=lab); cast.Update()
    lab_us = cast.GetOutput()

    # 3) Relabel (サイズ順に 1,2,3,... を付け直す)
    RLFilter = itk.RelabelComponentImageFilter[USImage, USImage]
    rl = RLFilter.New(Input=lab_us); rl.Update()
    comp = rl.GetOutput()

    # 4) 上位Kのみを1にマスク生成
    comp_arr = itk.array_from_image(comp)
    k = max(1, int(keep_top_k))
    out = np.zeros_like(comp_arr, dtype=np.uint8)
    # relabel 後は 1..N が大きい順
    for lbl in range(1, k+1):
        out |= (comp_arr == lbl).astype(np.uint8)
    return out

def original_nodes_from_contracted(H: nx.Graph, edge_paths: dict):
    keep=set()
    for (u,v) in H.edges:
        A,B=(u,v) if u<v else (v,u)
        path=edge_paths.get((A,B))
        if path: keep.update(path)
    keep.update(list(H.nodes))
    return keep

def prune_short_spurs_hybrid(H: nx.Graph, coords, spacing, edt_arr,
                             L_spur_mm=6.0, R_cut_mm=1.0,
                             protect_edges: set[tuple[int,int]] = frozenset()):
    H2=H.copy(); to_remove=[]
    for u,v in list(H2.edges()):
        ekey=(min(u,v),max(u,v))
        if ekey in protect_edges: continue
        du,dv=H2.degree[u],H2.degree[v]
        if not ((du==1) ^ (dv==1)): continue
        dz=(coords[u][0]-coords[v][0])*spacing[2]
        dy=(coords[u][1]-coords[v][1])*spacing[1]
        dx=(coords[u][2]-coords[v][2])*spacing[0]
        L=float(np.sqrt(dx*dx+dy*dy+dz*dz))
        if L>L_spur_mm: continue
        r=0.5*(float(edt_arr[tuple(coords[u])])+float(edt_arr[tuple(coords[v])]))
        if r<R_cut_mm: to_remove.append((u,v))
    H2.remove_edges_from(to_remove)
    return H2

def reconstruct_volume_from_seeds(orig_arr: np.ndarray, seed_coords: np.ndarray,
                                  connectivity: int = 26) -> np.ndarray:
    from collections import deque
    Z,Y,X=orig_arr.shape
    visited=np.zeros_like(orig_arr,bool); q=deque()
    for z,y,x in seed_coords:
        if 0<=z<Z and 0<=y<Y and 0<=x<X:
            visited[z,y,x]=True; q.append((int(z),int(y),int(x)))
    if connectivity==6:
        offs=[(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]
    else:
        offs=[(dz,dy,dx) for dz in (-1,0,1) for dy in (-1,0,1) for dx in (-1,0,1) if not (dz==dy==dx==0)]
    while q:
        z,y,x=q.popleft()
        for dz,dy,dx in offs:
            nz,ny,nx=z+dz,y+dy,x+dx
            if 0<=nz<Z and 0<=ny<Y and 0<=nx<X and orig_arr[nz,ny,nx] and not visited[nz,ny,nx]:
                visited[nz,ny,nx]=True; q.append((nz,ny,nx))
    return visited.astype(np.uint8)

def binary_dilate_arr(arr_bool: np.ndarray, radius_vox: int) -> np.ndarray:
    se = itk.FlatStructuringElement[3].Ball(int(radius_vox))
    img = itk.GetImageFromArray(arr_bool.astype(np.uint8))
    img = itk.binary_dilate_image_filter(img, kernel=se, foreground_value=1, background_value=0)
    return itk.array_from_image(img).astype(bool)

def smooth_radius_on_graph_general(G: nx.Graph, node_ids: list[int], radii_mm: np.ndarray, iters: int = 2):
    r = {n: float(v) for n,v in zip(node_ids, radii_mm)}
    for _ in range(iters):
        r2=r.copy()
        for n in node_ids:
            nb=list(G.neighbors(n))
            if nb: r2[n]=0.5*r[n]+0.5*np.mean([r[m] for m in nb if m in r])
        r=r2
    return np.array([r[n] for n in node_ids], np.float32)

def apply_branch_bloat_suppression(G: nx.Graph, node_ids_sel: list[int],
                                   radii_mm_sel_smooth: np.ndarray,
                                   junction_deg: int = 3, gamma: float = 0.25,
                                   tau_hops: float = 3.0, min_scale: float = 0.75):
    from collections import deque
    id_to_idx={n:i for i,n in enumerate(node_ids_sel)}
    sub=G.subgraph(node_ids_sel).copy()
    js=[n for n in sub.nodes if sub.degree[n]>=junction_deg]
    if len(js)==0 or gamma<=0: return radii_mm_sel_smooth.copy()
    INF=10**9; d={n:INF for n in sub.nodes}; q=deque()
    for s in js: d[s]=0; q.append(s)
    while q:
        u=q.popleft(); du=d[u]
        for v in sub.neighbors(u):
            if d[v]>du+1: d[v]=du+1; q.append(v)
    out=radii_mm_sel_smooth.copy()
    for n in node_ids_sel:
        dist=float(d[n]) if d[n]<INF else 1e6
        m=1.0 - gamma*np.exp(-dist/max(tau_hops,1e-6))
        m=float(np.clip(m, min_scale, 1.0))
        out[id_to_idx[n]] *= m
    return out

def variable_radius_geodesic_growth_cap(orig_mask_bool: np.ndarray, cap_bool: np.ndarray,
                                        seed_coords: np.ndarray, target_radius_mm: np.ndarray,
                                        spacing_xyz: tuple[float,float,float]) -> np.ndarray:
    Z,Y,X=orig_mask_bool.shape
    vmin=float(min(spacing_xyz))
    R_vox=np.rint(target_radius_mm/max(vmin,1e-6)).astype(np.int32)
    out=np.zeros_like(orig_mask_bool,np.uint8)
    growth={}
    for (z,y,x),r in zip(seed_coords,R_vox):
        z,y,x=int(z),int(y),int(x)
        if 0<=z<Z and 0<=y<Y and 0<=x<X and cap_bool[z,y,x]:
            out[z,y,x]=1; growth[(z,y,x)]=max(growth.get((z,y,x),0),int(r))
    offs=[(dz,dy,dx) for dz in (-1,0,1) for dy in (-1,0,1) for dx in (-1,0,1) if not (dz==dy==dx==0)]
    frontier=set(growth.keys())
    while frontier:
        new=set()
        for z,y,x in frontier:
            r=growth[(z,y,x)]
            if r<=0: continue
            nr=r-1
            for dz,dy,dx in offs:
                nz,ny,nx=z+dz,y+dy,x+dx
                if 0<=nz<Z and 0<=ny<Y and 0<=nx<X and cap_bool[nz,ny,nx]:
                    if out[nz,ny,nx]==0:
                        out[nz,ny,nx]=1; growth[(nz,ny,nx)]=max(growth.get((nz,ny,nx),0),nr); new.add((nz,ny,nx))
                    elif growth.get((nz,ny,nx),0)<nr:
                        growth[(nz,ny,nx)]=nr; new.add((nz,ny,nx))
        frontier=new
    return out

def assign_branch_ids(G: nx.Graph, coords: np.ndarray, spacing, H=None, edge_paths=None):
    if H is None or edge_paths is None:
        H,edge_paths = contract_degree2_paths(G, coords, spacing)
    table=[]; node2b={}; bid=1; comp_id=0
    for comp in nx.connected_components(H):
        comp_id+=1; sub=H.subgraph(comp)
        for u,v,data in sub.edges(data=True):
            path=data.get('path',[u,v]); L=float(data.get('length_mm',0.0))
            if L==0.0 and len(path)>=2:
                L=0.0
                for i in range(len(path)-1):
                    a,b=path[i],path[i+1]
                    dz=(coords[a][0]-coords[b][0])*spacing[2]
                    dy=(coords[a][1]-coords[b][1])*spacing[1]
                    dx=(coords[a][2]-coords[b][2])*spacing[0]
                    L+=float(np.sqrt(dx*dx+dy*dy+dz*dz))
            table.append({"branch_id":bid,"component_id":comp_id,"end_u":int(u),"end_v":int(v),
                          "n_nodes":int(len(path)),"length_mm":L})
            for n in path: node2b.setdefault(int(n),set()).add(bid)
            bid+=1
    return table, node2b, H, edge_paths

def save_branch_id_skeleton_nifti(skel_img: itk.Image, coords: np.ndarray,
                                  node_to_branches: dict[int,set], out_path: str,
                                  junction_label: int = 0, dtype=np.uint16):
    arr_s = itk.array_from_image(skel_img).astype(bool)
    lab = np.zeros_like(arr_s, dtype=dtype)
    for n,bids in node_to_branches.items():
        z,y,x = map(int, coords[n])
        if arr_s[z,y,x]:
            lab[z,y,x] = dtype(next(iter(bids))) if len(bids)==1 else dtype(junction_label)
    out = itk.GetImageFromArray(lab); out.CopyInformation(skel_img)
    safe_itk_write(out, out_path)

def label_volume_by_nearest_branch(final_mask_img_uc: itk.Image, skel_img: itk.Image,
                                   coords: np.ndarray, node_to_branches: dict[int,set],
                                   junction_label: int = 0, dtype=np.uint16, use_scipy: bool = True):
    mask = itk.array_from_image(final_mask_img_uc).astype(bool)
    skel_arr = itk.array_from_image(skel_img).astype(bool)
    spacing = np.array(final_mask_img_uc.GetSpacing(), dtype=float)
    sampling = (spacing[2], spacing[1], spacing[0])  # (z,y,x)
    seed = np.zeros_like(mask, dtype=dtype)
    for n,bids in node_to_branches.items():
        z,y,x=map(int, coords[n])
        if skel_arr[z,y,x]:
            seed[z,y,x] = dtype(next(iter(bids))) if len(bids)==1 else dtype(junction_label)
    if use_scipy:
        inv=(~(seed>0)).astype(np.uint8)
        _,inds = ndi.distance_transform_edt(inv, sampling=sampling, return_indices=True)
        zi,yi,xi = inds; out = np.where(mask, seed[zi,yi,xi], 0).astype(dtype)
    else:
        out = np.zeros_like(seed, dtype=dtype)
    out_img = itk.GetImageFromArray(out); out_img.CopyInformation(final_mask_img_uc)
    return out_img

def skeleton_from_node_ids(skel_img, coords, keep_nodes, dtype=np.uint8):
    arr=np.zeros_like(itk.array_from_image(skel_img), dtype=dtype)
    for n in keep_nodes:
        z,y,x=map(int, coords[n]); arr[z,y,x]=1
    out=itk.GetImageFromArray(arr); out.CopyInformation(skel_img)
    return out

# ====================== LMT 保護のためのヘルパ ======================
def physical_coords_from_ijk(coords: np.ndarray, img: itk.Image) -> np.ndarray:
    """coords: (N,3) = (z,y,x) -> LPS 物理座標 (N,3)"""
    spacing = np.array(img.GetSpacing(), float)  # (sx,sy,sz)
    origin  = np.array(img.GetOrigin(),  float)  # (ox,oy,oz)
    D = np.array(img.GetDirection(), float).reshape(3,3)  # 3x3
    xyz = np.stack([coords[:,2]*spacing[0], coords[:,1]*spacing[1], coords[:,0]*spacing[2]], axis=1)
    return origin + xyz @ D.T

def patient_axes_from_itk(img: itk.Image):
    """ITKはLPS座標なので、標準軸はそのまま単位ベクトル"""
    ax_left = np.array([1.0,0.0,0.0], float)   # +X: Left
    ax_post = np.array([0.0,1.0,0.0], float)   # +Y: Posterior
    ax_sup  = np.array([0.0,0.0,1.0], float)   # +Z: Superior
    return ax_left, ax_post, ax_sup

def leaf_chain_length_to_first_junction(sub: nx.Graph, coords: np.ndarray,
                                        spacing: tuple[float,float,float], leaf: int):
    """leaf から最初の junction までの物理長 (mm) と経路"""
    assert sub.degree[leaf]==1
    sx,sy,sz = spacing  # (sx,sy,sz)
    path=[leaf]
    prev=None; cur=leaf
    nbr=list(sub.neighbors(cur))[0]
    path.append(nbr); prev,cur=cur,nbr
    L=0.0
    while sub.degree[cur]==2:
        # add length prev->cur
        dz=(coords[cur][0]-coords[prev][0])*sz
        dy=(coords[cur][1]-coords[prev][1])*sy
        dx=(coords[cur][2]-coords[prev][2])*sx
        L+=float(np.sqrt(dx*dx+dy*dy+dz*dz))
        nxt=[w for w in sub.neighbors(cur) if w!=prev]
        if not nxt: break
        prev,cur = cur,nxt[0]
        path.append(cur)
    # 最後のエッジ分
    dz=(coords[cur][0]-coords[prev][0])*sz
    dy=(coords[cur][1]-coords[prev][1])*sy
    dx=(coords[cur][2]-coords[prev][2])*sx
    L+=float(np.sqrt(dx*dx+dy*dy+dz*dz))
    return L, path

def _endpoint_forward_unit(sub: nx.Graph, coords: np.ndarray, img: itk.Image, n: int):
    """葉 n の“前方”単位ベクトル（物理）。近傍1点との方向。"""
    if sub.degree[n]!=1: return None
    m = list(sub.neighbors(n))[0]
    sx,sy,sz = img.GetSpacing()
    v = np.array([(coords[m][2]-coords[n][2])*sx,
                  (coords[m][1]-coords[n][1])*sy,
                  (coords[m][0]-coords[n][0])*sz], dtype=float)
    nrm = float(np.linalg.norm(v))
    return v/nrm if nrm>1e-12 else None

def select_lmt_root_leaf(
    G, coords, edt_arr, img, selected: set[int],
    w_left=0.30, w_sup=0.20, w_dir=0.20, w_rad=0.15, w_len=0.15,
    left_frac=0.5, z_frac=0.4
):
    sub = G.subgraph(selected)
    leaves = [n for n in sub.nodes if sub.degree[n]==1]
    if not leaves: return None

    P = physical_coords_from_ijk(coords, img)             # LPS物理
    ax_left, _, ax_sup = patient_axes_from_itk(img)

    P_sel = P[list(selected)]
    x_all = P_sel @ ax_left
    z_all = P_sel @ ax_sup
    x_med = np.median(x_all)
    z_thr = np.quantile(z_all, 1.0 - z_frac)

    # 幹長（葉→最初の分岐）を先に
    len_map={}
    for n in leaves:
        Lmm,_ = leaf_chain_length_to_first_junction(sub, coords, spacing=img.GetSpacing(), leaf=n)
        len_map[n]=Lmm
    vals=np.array(list(len_map.values()),float); Lmin=float(vals.min()) if vals.size else 0.0
    Lmax=float(vals.max()) if vals.size else 1.0; denom=max(Lmax-Lmin,1e-6)

    def zscore(v, all_vals):
        mu=np.median(all_vals); sd=np.std(all_vals)+1e-6
        return (v-mu)/sd

    best=None; best_s=-1e9
    def score_of(n, relax=False):
        p=P[n]; x=float(p@ax_left); z=float(p@ax_sup)
        if not relax:
            if x < x_med: return None  # 右側は棄却（LMTは左）
            if z < z_thr: return None  # 下（尾側）は棄却
        fwd=_endpoint_forward_unit(sub, coords, img, n)
        dir_up=max(0.0, float(fwd@ax_sup)) if fwd is not None else 0.0
        r=float(edt_arr[tuple(coords[n])])
        L_norm=(len_map[n]-Lmin)/denom
        s=(w_left*zscore(x,x_all) + w_sup*zscore(z,z_all) +
           w_dir*dir_up + w_rad*r + w_len*L_norm)
        return s

    # まず緩い事前フィルタありで
    for n in leaves:
        s=score_of(n, relax=False)
        if s is not None and s>best_s: best_s, best = s, n
    # どれも通らなければフィルタなしで
    if best is None:
        for n in leaves:
            s=score_of(n, relax=True)
            if s is not None and s>best_s: best_s, best = s, n
    return best

def lmt_protect_edges(G, coords, edt_arr, img, selected: set[int]) -> set[tuple[int,int]]:
    """LMT 根→最初の分岐までの“太さ優先”パスのエッジ集合（min(i,j),max(i,j))"""
    sub = G.subgraph(selected)
    root = select_lmt_root_leaf(G, coords, edt_arr, img, selected)
    if root is None: return set()
    junctions = [n for n in sub.nodes if sub.degree[n] >= 3]
    if not junctions: return set()

    def edge_cost(u,v):
        r=0.5*(float(edt_arr[tuple(coords[u])])+float(edt_arr[tuple(coords[v])]))
        return 1.0/max(r,1e-3)  # 太いほど安い

    import heapq
    dist={root:0.0}; prev={}
    pq=[(0.0,root)]; seen=set(); best_j=None
    while pq and len(seen)<sub.number_of_nodes():
        d,u=heapq.heappop(pq)
        if u in seen: continue
        seen.add(u)
        if sub.degree[u]>=3 and u!=root:
            best_j=u; break
        for v in sub.neighbors(u):
            nd=d+edge_cost(u,v)
            if nd < dist.get(v, float('inf')):
                dist[v]=nd; prev[v]=u; heapq.heappush(pq,(nd,v))
    if best_j is None: return set()
    path=[best_j]
    while path[-1]!=root: path.append(prev[path[-1]])
    path=path[::-1]

    prot=set()
    for a,b in zip(path, path[1:]): prot.add((min(a,b),max(a,b)))
    return prot

# ====================== ROI・特徴・ペアワイズ（GraphCut） ======================
def build_roi_from_mask_and_skeleton(M0_uc: itk.Image, skel_img: itk.Image,
                                     dilate_vox_mask=4, dilate_vox_skel=1,
                                     fg_erode_vox=1, bg_shell_vox=1, bg_shell_mm=1.0):
    M0=_to_uc_bool(M0_uc); skel=itk.array_from_image(skel_img).astype(bool)
    roi = binary_morph(M0, dilate_vox_mask, "dilate")
    skel_band = binary_morph(skel, dilate_vox_skel, "dilate")
    fg_core = binary_morph(M0, int(fg_erode_vox), "erode")
    fg = np.logical_or(fg_core, np.logical_and(skel_band, roi))
    try:
        sp=np.array(M0_uc.GetSpacing(),float); shell_mm_eff=max(float(bg_shell_mm), float(min(sp))*0.99)
        bg=hard_bg_ring_mm(M0, roi, M0_uc, shell_mm=shell_mm_eff, base_dilate_vox=int(dilate_vox_mask))
        if bg.sum()==0:
            dil_d=binary_morph(M0,dilate_vox_mask,"dilate")
            dil_dbg=binary_morph(M0,dilate_vox_mask+max(int(bg_shell_vox),1),"dilate")
            bg=np.logical_and(np.logical_and(dil_dbg,~dil_d), roi)
    except Exception:
        dil_d=binary_morph(M0,dilate_vox_mask,"dilate")
        dil_dbg=binary_morph(M0,dilate_vox_mask+max(int(bg_shell_vox),1),"dilate")
        bg=np.logical_and(np.logical_and(dil_dbg,~dil_d), roi)
    # 競合回避
    fg_dil1=binary_morph(fg,1,"dilate")
    bg=np.logical_and(bg, ~fg_dil1); fg=np.logical_and(fg, ~bg)
    return roi.astype(bool), fg.astype(bool), bg.astype(bool)

def prepare_unary_from_prob(P: np.ndarray, T: float = 0.8, eps: float = 1e-6):
    P=np.clip(P,0,1).astype(np.float32)
    if T is not None and T>0: P=P**(1.0/float(T))
    P=np.clip(P,eps,1.0-eps)
    return (-np.log(P)).astype(np.float32), (-np.log(1.0-P)).astype(np.float32)

def compute_multiscale_features(I_hu_norm: np.ndarray, sigmas_vox: List[float]):
    I = I_hu_norm.astype(np.float32, copy=False)

    V_list, E_list = [], []
    Gx_list, Gy_list, Gz_list = [], [],[]

    for s in sigmas_vox:
        # Vesselness
        V = frangi(I, sigmas=[s], alpha=0.5, beta=0.5, gamma=15, black_ridges=False)
        V = np.nan_to_num(V.astype(np.float32), nan=0.0)
        V_list.append(V)

        # 勾配（平滑後の ∇I）
        Ig = gaussian(I, sigma=s, preserve_range=True)
        gx, gy, gz = np.gradient(Ig.astype(np.float32))
        E = np.sqrt(gx*gx + gy*gy + gz*gz).astype(np.float32)
        E_list.append(E)
        Gx_list.append(gx); Gy_list.append(gy); Gz_list.append(gz)

    Vstk = np.stack(V_list, axis=-1)               # (Z,Y,X,K)
    idx  = np.argmax(Vstk, axis=-1)                # Vesselness 最大スケール
    Vopt = Vstk.max(axis=-1).astype(np.float32)

    def _gather(lst):
        arr = np.stack(lst, axis=-1)
        return np.take_along_axis(arr, idx[..., None], axis=-1)[..., 0].astype(np.float32)

    Eopt = _gather(E_list)
    Gx   = _gather(Gx_list); Gy = _gather(Gy_list); Gz = _gather(Gz_list)
    gnorm = np.sqrt(Gx*Gx + Gy*Gy + Gz*Gz) + 1e-6
    Gvec  = np.stack([Gx/gnorm, Gy/gnorm, Gz/gnorm], axis=-1).astype(np.float32)  # 単位ベクトル

    return {"V": Vopt, "E": Eopt, "G": Gvec}

def compute_centerline_tangent_field(
    skel_img: itk.Image,
    G: nx.Graph,
    coords: np.ndarray,             # coords[n] は (z,y,x)
    vol_shape: Tuple[int, int, int],
    neighbor_hops: int = 1,
    assign_mask: np.ndarray | None = None,  # True の位置にのみベクトルを配布（任意）
) -> np.ndarray:
    """
    出力: dir_vec[z,y,x,3] in R^3（単位ベクトル、無信頼は0）
    - G に存在するノードだけを使う（サブグラフ対応）
    - spacing は (sz, sy, sx) を (z,y,x) に対応させて掛ける
    - KDTree の返り値（0..k-1）→ ノードIDへの復元を正しく行う
    - assign_mask があればその範囲にだけベクトルを配布（計算量/メモリ削減）
    """
    # --- ノード集合（サブグラフ対応） ---
    node_ids = np.fromiter(G.nodes, dtype=np.int64, count=G.number_of_nodes())
    if node_ids.size == 0:
        return np.zeros(vol_shape + (3,), dtype=np.float32)

    # KDTree 用の点列（node_ids の順に並ぶ）
    pts = coords[node_ids].astype(np.int32)  # (N,3) = (z,y,x)
    tree = cKDTree(pts)

    # spacing を (sz,sy,sx) → (z,y,x) に対応させる
    sp = np.array([skel_img.GetSpacing()[2],
                   skel_img.GetSpacing()[1],
                   skel_img.GetSpacing()[0]], dtype=np.float32)

    # --- 各ノードの接線（局所PCA） ---
    tangents: Dict[int, np.ndarray] = {}
    for n in map(int, node_ids):
        p0 = coords[n].astype(np.float32)
        nbrs = list(G.neighbors(n))
        if not nbrs:
            tangents[n] = np.array([0, 0, 0], dtype=np.float32)
            continue
        P = []
        for m in nbrs:
            v = (coords[int(m)].astype(np.float32) - p0) * sp  # (z,y,x)×(sz,sy,sx)
            P.append(v)
        P = np.stack(P, axis=0)
        try:
            _, _, Vt = np.linalg.svd(P, full_matrices=False)
            t = Vt[0]
        except np.linalg.LinAlgError:
            t = np.array([0, 0, 0], dtype=np.float32)
        nrm = float(np.linalg.norm(t))
        tangents[n] = (t / nrm).astype(np.float32) if nrm > 1e-12 else np.array([0, 0, 0], np.float32)

    # --- 全ボクセル（または assign_mask 上だけ）へ最近ノードの接線を配布 ---
    if assign_mask is not None:
        zz, yy, xx = np.where(assign_mask)
        query_pts = np.stack([zz, yy, xx], axis=1).astype(np.int32)
        _, nn = tree.query(query_pts, k=1)
        # KDTree のインデックス -> ノードID
        nn_node_ids = node_ids[nn.astype(int)]
        vecs = np.stack([tangents[int(i)] for i in nn_node_ids], axis=0).astype(np.float32)

        dir_vec = np.zeros(vol_shape + (3,), dtype=np.float32)
        dir_vec[zz, yy, xx, :] = vecs
        return dir_vec
    else:
        Z, Y, X = vol_shape
        grid = np.stack(np.meshgrid(np.arange(Z), np.arange(Y), np.arange(X), indexing='ij'), axis=-1).reshape(-1, 3)
        _, nn = tree.query(grid, k=1)
        nn_node_ids = node_ids[nn.astype(int)]
        t_all = np.stack([tangents[int(i)] for i in nn_node_ids], axis=0)
        return t_all.reshape(Z, Y, X, 3).astype(np.float32)

def build_pairwise_3d(I_norm: np.ndarray, V: np.ndarray, E: np.ndarray, dir_vec: np.ndarray,
                      roi_bool: np.ndarray, sigma_I=40.0, sigma_x=1.0,
                      alpha_E=0.5, alpha_dir=0.6, alpha_V=0.4,
                      neighborhood=18, k_diag=1.0,
                      gvec: np.ndarray | None = None,
                      edge_anisotropy_power: float = 1.0,
                      spacing_xyz: Tuple[float, float, float] | None = None):
    """
    物理距離(mm)でエッジ重みを計算する版。spacing_xyz は ITK の GetSpacing()（(sx,sy,sz)）を渡す。
    sigma_x も mm 単位として解釈される。
    """
    Z, Y, X = I_norm.shape
    idx3d = -np.ones_like(roi_bool, np.int64)
    roi_idx = np.where(roi_bool)
    idx3d[roi_idx] = np.arange(len(roi_idx[0]), dtype=np.int64)

    # 近傍定義
    offs = []
    for dz in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dz == dy == dx == 0:
                    continue
                L1 = abs(dz) + abs(dy) + abs(dx)
                Linf = max(abs(dz), abs(dy), abs(dx))
                if neighborhood == 6 and L1 == 1:
                    offs.append((dz, dy, dx))
                elif neighborhood == 18 and (L1 == 1 or L1 == 2):
                    offs.append((dz, dy, dx))
                elif neighborhood == 26 and Linf == 1:
                    offs.append((dz, dy, dx))

    # spacing（x,y,z の順で受け取り、(z,y,x) に対応させて使う）
    if spacing_xyz is None:
        sx = sy = sz = 1.0
    else:
        sx, sy, sz = float(spacing_xyz[0]), float(spacing_xyz[1]), float(spacing_xyz[2])

    uL, vL, wL = [], [], []
    I = I_norm.astype(np.float32)
    Emax = float(E[roi_bool].max() + 1e-6)

    for z, y, x in zip(*roi_idx):
        u = idx3d[z, y, x]
        for dz, dy, dx in offs:
            nz, ny, nx = z + dz, y + dy, x + dx
            if 0 <= nz < Z and 0 <= ny < Y and 0 <= nx < X and roi_bool[nz, ny, nx]:
                v = idx3d[nz, ny, nx]
                if v < 0 or v <= u:
                    continue

                # --- 物理距離での重み ---
                dI = I[z, y, x] - I[nz, ny, nx]
                # (z,y,x) → (dz*sz, dy*sy, dx*sx)
                dX2 = float((dz * sz) ** 2 + (dy * sy) ** 2 + (dx * sx) ** 2)
                base = np.exp(-(dI * dI) / (2 * sigma_I * sigma_I)) * np.exp(-dX2 / (2 * sigma_x * sigma_x))
                # 物理距離で対角は自動で長くなるため k_diag=1.0 推奨（互換のため残す）
                if (abs(dz) + abs(dy) + abs(dx)) == 2:
                    base *= float(k_diag)

                Em = ((E[z, y, x] + E[nz, ny, nx]) * 0.5) / (Emax + 1e-6)

                # 辺方向（物理座標系, (z,y,x)）
                uvec_phys = np.array([dz * sz, dy * sy, dx * sx], np.float32)
                uhat = uvec_phys / (np.linalg.norm(uvec_phys) + 1e-6)

                # 勾配項：横切る辺をより弱める
                if gvec is not None:
                    gh0 = gvec[z, y, x]
                    gh1 = gvec[nz, ny, nx]
                    cross0 = abs(float(np.dot(uhat, gh0)))
                    cross1 = abs(float(np.dot(uhat, gh1)))
                    cross = 0.5 * (cross0 + cross1)
                    cross = cross ** float(edge_anisotropy_power)
                    phiE = np.exp(-alpha_E * Em * cross)
                else:
                    phiE = np.exp(-alpha_E * Em)

                t = dir_vec[z, y, x]
                phiD = 1.0 + alpha_dir * abs(float(np.dot(uhat, t)))
                phiV = 1.0 + alpha_V * float((V[z, y, x] + V[nz, ny, nx]) * 0.5)

                w = base * phiE * phiD * phiV
                uL.append(int(u)); vL.append(int(v)); wL.append(float(w))

    w = np.array(wL, np.float32)
    if w.size == 0:
        return np.array([], np.int64), np.array([], np.int64), np.array([], np.float32)

    cap = np.quantile(w, 0.95)
    w = np.minimum(w, cap)
    w /= (w.mean() + 1e-8)
    keep = w > 2e-4
    return np.asarray(uL, np.int64)[keep], np.asarray(vL, np.int64)[keep], w[keep].astype(np.float32)


def run_graph_cut_roi(D_fg, D_bg, edges_u, edges_v, w, hard_fg_mask, hard_bg_mask, lam=5.0):
    N=D_fg.size; g=maxflow.Graph[float](N, edges_u.size); _=g.add_nodes(N)
    INF=1e9; Df,Db=D_fg.ravel(),D_bg.ravel()
    for i in range(N): g.add_tedge(i, Df[i], Db[i])
    if hard_fg_mask is not None:
        for i in np.where(hard_fg_mask.ravel())[0]: g.add_tedge(int(i), INF, 0.0)
    if hard_bg_mask is not None:
        for i in np.where(hard_bg_mask.ravel())[0]: g.add_tedge(int(i), 0.0, INF)
    for uu,vv,ww in zip(edges_u,edges_v,w): g.add_edge(int(uu),int(vv), lam*float(ww), lam*float(ww))
    g.maxflow()
    return np.array([g.get_segment(i)==0 for i in range(N)],bool)

# ====================== 事前クリーンアップ（LMT保護付き） ======================
def cleaned_centerline_for_roi(M0_mask_path: str, L_loop_mm=3.0, R_thin_mm=0.8, L_spur_mm=6.0,
                               diag_penalty=1.0, angle_penalty=0.5, pre_radius=2):
    skel_img = skeletonize_sitk(M0_mask_path, threshold=None, pre_radius=pre_radius)
    G, coords = skel_to_graph(skel_img, 26)
    M0_uc = itk.imread(M0_mask_path, itk.UC)
    dist_img = edt_inside_mm_from_binary_uc(M0_uc)
    edt_arr = itk.array_from_image(dist_img)
    spacing = M0_uc.GetSpacing()

    # LMT保護エッジを作成（最大連結成分を選択）
    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    selected = set(comps[0]) if comps else set(G.nodes)
    prot = lmt_protect_edges(G, coords, edt_arr, M0_uc, selected)

    G_noloop = prune_loops_by_cycle_basis(G, coords, edt_arr, spacing,
                                          L_min_mm=L_loop_mm, R_min_mm=R_thin_mm,
                                          diag_penalty=diag_penalty, angle_penalty=angle_penalty,
                                          protect_edges=prot)
    H, edge_paths = contract_degree2_paths(G_noloop, coords, spacing)
    H_pruned = prune_short_spurs_hybrid(H, coords, spacing, edt_arr,
                                        L_spur_mm=L_spur_mm, R_cut_mm=1.0,
                                        protect_edges=prot)
    keep_nodes = original_nodes_from_contracted(H_pruned, edge_paths)
    if len(keep_nodes)==0: return skel_img, G, coords
    skel_clean = skeleton_from_node_ids(skel_img, coords, keep_nodes)
    G_clean = G_noloop.subgraph(keep_nodes).copy()
    return skel_clean, G_clean, coords

# ====================== 事後処理（LMT保護付き） ======================
def post_cleanup_and_label(final_mask_uc: itk.Image, save_base: Path,
                           L_loop_mm=3.0, R_thin_mm=0.8, L_spur_mm=6.0,
                           diag_penalty=1.0, angle_penalty=0.5,
                           graph_smooth_iters=2, min_radius_mm=0.8,
                           allow_bridge_extra_vox=1, post_smooth_radius_vox=1,
                           do_geom_growth: bool = False,   # 可変半径の成長をするか
                           do_surface_close: bool = False  # 表面クロージングをするか
                           ):
    tmp = save_base.with_name("__tmp_refined_for_skel.nii.gz")
    safe_itk_write(final_mask_uc, tmp)
    skel_img = skeletonize_sitk(str(tmp), threshold=None, pre_radius=2)
    try: tmp.unlink(missing_ok=True)
    except: pass

    G, coords = skel_to_graph(skel_img, 26)
    dist_img = edt_inside_mm_from_binary_uc(final_mask_uc)
    edt_arr = itk.array_from_image(dist_img)
    spacing = final_mask_uc.GetSpacing()

    comps = sorted(nx.connected_components(G), key=len, reverse=True)
    selected = set(comps[0]) if comps else set(G.nodes)
    prot = lmt_protect_edges(G, coords, edt_arr, final_mask_uc, selected)

    G_noloop = prune_loops_by_cycle_basis(G, coords, edt_arr, spacing,
                                          L_min_mm=L_loop_mm, R_min_mm=R_thin_mm,
                                          diag_penalty=diag_penalty, angle_penalty=angle_penalty,
                                          protect_edges=prot)
    H, edge_paths = contract_degree2_paths(G_noloop, coords, spacing)
    H_pruned = prune_short_spurs_hybrid(H, coords, spacing, edt_arr,
                                        L_spur_mm=L_spur_mm, R_cut_mm=1.0,
                                        protect_edges=prot)
    keep_nodes = original_nodes_from_contracted(H_pruned, edge_paths)
    if not keep_nodes: keep_nodes=set(G.nodes)
    G_final = G_noloop.subgraph(keep_nodes).copy()

    # 代表中心線（最大2成分）
    comps2 = sorted(nx.connected_components(G_final), key=len, reverse=True)
    if comps2:
        selected2 = set.union(*comps2[:2]) if len(comps2) >= 2 else set(comps2[0])
    else:
        selected2 = set(G_final.nodes)
    skel_selected_img = skeleton_from_node_ids(skel_img, coords, selected2)

    # “可変半径”で軽く再構成（cleanup と同じ骨格）
    mask_arr = itk.array_from_image(final_mask_uc).astype(bool)
    base_arr = np.clip(mask_arr | itk.array_from_image(skel_selected_img).astype(bool), 0, 1).astype(np.uint8)
    node_ids_sel = list(selected2)
    edt_np = itk.array_from_image(dist_img)
    radii_mm_sel = np.array([max(float(edt_np[tuple(coords[n])]), float(min_radius_mm)) for n in node_ids_sel], np.float32)
    radii_mm_sel = smooth_radius_on_graph_general(G_final, node_ids_sel, radii_mm_sel, iters=graph_smooth_iters)
    radii_mm_sel = apply_branch_bloat_suppression(G_final, node_ids_sel, radii_mm_sel,
                                                  junction_deg=3, gamma=0.25, tau_hops=3.0, min_scale=0.75)

    if do_geom_growth:
        cap_orig = binary_dilate_arr(mask_arr, int(allow_bridge_extra_vox))
        cap_skel = binary_dilate_arr(itk.array_from_image(skel_selected_img).astype(bool), 1)
        cap_bool = np.logical_or(cap_orig, cap_skel)
        seed_coords = coords[node_ids_sel]
        recon = variable_radius_geodesic_growth_cap(mask_arr, cap_bool, seed_coords, radii_mm_sel, final_mask_uc.GetSpacing())
        final_arr = np.clip(base_arr | recon, 0, 1).astype(np.uint8)
        final_img_uc = itk.GetImageFromArray(final_arr); final_img_uc.CopyInformation(final_mask_uc)
        if do_surface_close:
            se = itk.FlatStructuringElement[3].Ball(int(post_smooth_radius_vox))
            out_img = itk.binary_morphological_closing_image_filter(final_img_uc, kernel=se, foreground_value=1, safe_border=True)
        else:
            out_img = final_img_uc
    else:
        # 幾何を変えない：GraphCut出力をそのまま final として採用
        out_img = final_mask_uc
    # 枝ID
    G_branch = G_final.subgraph(selected2).copy()
    branch_table, node_to_branches, Hc, edge_paths = assign_branch_ids(G_branch, coords, final_mask_uc.GetSpacing())
    stem = save_base.stem[:-4] if save_base.stem.endswith('.nii') else save_base.stem
    out_dir = save_base.parent if str(save_base.parent)!='' else Path('.')
    skel_id_path = out_dir / f"{stem}_branches_skeleton.nii.gz"
    vol_id_path  = out_dir / f"{stem}_branches_volume.nii.gz"
    save_branch_id_skeleton_nifti(skel_selected_img, coords, node_to_branches, str(skel_id_path))
    branch_vol_img = label_volume_by_nearest_branch(out_img, skel_selected_img, coords, node_to_branches,
                                                    junction_label=0, dtype=np.uint16, use_scipy=True)
    safe_itk_write(branch_vol_img, str(vol_id_path))
    safe_itk_write(out_img, save_base)
    return out_img, skel_selected_img, branch_vol_img

# ====================== メイン（GraphCut + 前後処理） ======================
def refine_segment_and_label(I_cta_path: str | Path, P_prob_path: str | Path,
                             M0_mask_path: str | Path, out_base_path: str | Path,
                             params: dict | None = None):
    params = params or {}
    # GC params
    sigmas = params.get('sigmas_vox', [0.6,0.9,1.2,1.6])
    sigma_I=float(params.get('sigma_I',35.0)); sigma_x=float(params.get('sigma_x',0.9))
    alpha_E=float(params.get('alpha_E',0.4)); alpha_dir=float(params.get('alpha_dir',0.4)); alpha_V=float(params.get('alpha_V',0.3))
    lam=float(params.get('lam',7.0)); T=float(params.get('temp',0.9))
    neighborhood=int(params.get('neighborhood',6)); k_diag=float(params.get('k_diag',0.6))
    dil_mask=int(params.get('dilate_vox_mask',4)); dil_skel=int(params.get('dilate_vox_skel',1))
    fg_erode=int(params.get('fg_erode_vox',2)); bg_shell=int(params.get('bg_shell_vox',2)); bg_shell_mm=float(params.get('bg_shell_mm',1.5))
    local_win=int(params.get('local_norm_win',7)); v_clip_q=float(params.get('v_clip_q',0.95))
    # cleanup params
    L_loop_mm=float(params.get('L_loop_mm',3.0)); R_thin_mm=float(params.get('R_thin_mm',0.8))
    L_spur_mm=float(params.get('L_spur_mm',6.0)); diag_penalty=float(params.get('diag_penalty',1.0))
    angle_penalty=float(params.get('angle_penalty',0.5)); graph_smooth_iters=int(params.get('graph_smooth_iters',2))
    min_radius_mm=float(params.get('min_radius_mm',0.8)); allow_bridge_extra_vox=float(params.get('allow_bridge_extra_vox',1.5))
    post_smooth_radius_vox=int(params.get('post_smooth_radius_vox',1))

    # read
    I_cta=itk.imread(str(I_cta_path), itk.F)
    P_prob=itk.imread(str(P_prob_path), itk.F)
    M0_uc=itk.imread(str(M0_mask_path), itk.UC)

    I=itk.array_from_image(I_cta).astype(np.float32)
    P=np.clip(itk.array_from_image(P_prob).astype(np.float32),0,1)
    M0=_to_uc_bool(M0_uc); ref=M0_uc

    I=np.clip(I,-200.0,800.0)
    rim=M0|ndi.binary_dilation(M0,iterations=4)
    mu,sd=float(np.mean(I[rim])), float(np.std(I[rim])+1e-6)
    I_norm=(I-mu)/sd

    # centerline cleanup (LMT保護あり)
    skel_clean, G_clean, coords = cleaned_centerline_for_roi(str(M0_mask_path),
                                                             L_loop_mm=L_loop_mm, R_thin_mm=R_thin_mm, L_spur_mm=L_spur_mm,
                                                             diag_penalty=diag_penalty, angle_penalty=angle_penalty, pre_radius=2)

    # ROI / seeds
    roi_bool, hard_fg, hard_bg = build_roi_from_mask_and_skeleton(M0_uc, skel_clean,
                                                                  dilate_vox_mask=dil_mask, dilate_vox_skel=dil_skel,
                                                                  fg_erode_vox=fg_erode, bg_shell_vox=bg_shell, bg_shell_mm=bg_shell_mm)

    # features
    feats=compute_multiscale_features(I_norm, sigmas); V=feats['V']; E=feats['E']; G=feats['G']
    E_norm=normalize_local_max(E,win=local_win)
    v_thr=np.quantile(V[roi_bool], v_clip_q) if roi_bool.any() else np.quantile(V, v_clip_q)
    V_norm=normalize_local_max(np.minimum(V,v_thr).astype(np.float32), win=local_win)

    # ROI / seeds gate
    prob_gate = float(params.get('roi_prob_gate',   0.15))
    edge_gate = float(params.get('roi_edge_gate',   0.10))
    v_gate    = float(params.get('roi_vessel_gate', 0.05))
    outside = roi_bool & (~M0)
    gate = (P > prob_gate) | (E_norm > edge_gate) | (V_norm > v_gate)
    roi_bool = (roi_bool & M0) | (outside & (gate | hard_bg))

    # centerline direction field
    skel_mask = itk.array_from_image(skel_clean).astype(bool)
    dir_valid = binary_morph(skel_mask, 3, "dilate")
    dir_field = compute_centerline_tangent_field(
        skel_clean, G_clean, coords, vol_shape=I.shape, assign_mask=dir_valid
    )
    dir_field[~dir_valid] = 0.0

    # Unary
    D_fg,D_bg=prepare_unary_from_prob(P,T)
    prior_scale_mm = float(params.get('prior_scale_mm', params.get('bg_shell_mm', 1.5)))
    beta_out = float(params.get('prior_beta_out', 1.0))
    beta_in  = float(params.get('prior_beta_in',  0.3))
    sp = np.array(ref.GetSpacing(), float)
    d_in  = ndi.distance_transform_edt(M0,  sampling=sp)
    d_out = ndi.distance_transform_edt(~M0, sampling=sp)
    sdist = d_out.copy()
    sdist[M0] = -d_in[M0]
    scale = max(prior_scale_mm, 1e-3)
    D_fg += beta_out * np.clip(sdist,  0, None) / scale
    D_bg += beta_in  * np.clip(-sdist, 0, None) / scale
    D_fg_roi=D_fg[roi_bool]
    D_bg_roi=D_bg[roi_bool]

    # Pairwise（物理距離版）
    u,v,w = build_pairwise_3d(
        I_norm, V_norm, E_norm, dir_field, roi_bool,
        sigma_I=sigma_I, sigma_x=sigma_x, alpha_E=alpha_E, alpha_dir=alpha_dir, alpha_V=alpha_V,
        neighborhood=neighborhood, k_diag=k_diag,  # 物理化しても互換のため残す
        gvec=G, edge_anisotropy_power=1.5, spacing_xyz=ref.GetSpacing()
    )

    seg_roi=run_graph_cut_roi(D_fg_roi,D_bg_roi,u,v,w, hard_fg[roi_bool], hard_bg[roi_bool], lam=lam)
    M1=np.zeros_like(M0,bool); M1[roi_bool]=seg_roi

    # 軽いアーチファクト掃除
    anchor=np.logical_or(M0, binary_morph(skel_mask,1,"dilate"))
    lab,nlab=ndi.label(M1, structure=np.ones((3,3,3),dtype=np.uint8))
    keep=np.unique(lab[anchor]); keep=keep[keep>0]
    M1=np.isin(lab, keep)
    sizes=np.bincount(lab.ravel()); small=np.where((sizes<int(params.get("min_component_vox",50)))&(np.arange(len(sizes))>0))[0]
    M1 &= ~np.isin(lab, small)

    # --- 5.5) 浮遊ゴミ除去：最大連結成分 上位Kのみ保持 ---
    keep_topk = int(params.get('keep_topk', 2))   # 既定=2
    if keep_topk > 0:
        M1_uc = _itk_from_bool(M1, ref)
        topk_uc_arr = keep_topk_components_binary(M1_uc, keep_top_k=keep_topk)
        M1 = (topk_uc_arr > 0)

    refined_img=_itk_from_bool(M1, ref)
    out_base=Path(out_base_path).with_suffix(".nii.gz")
    safe_itk_write(refined_img, out_base.with_name(out_base.stem.replace(".nii","")+"_refined.nii.gz"))

    # 後処理 + 枝ID
    out_img, skel_selected_img, branch_vol_img = post_cleanup_and_label(
        refined_img, save_base=out_base.with_name(out_base.stem.replace(".nii","")+"_final.nii.gz"),
        L_loop_mm=L_loop_mm, R_thin_mm=R_thin_mm, L_spur_mm=L_spur_mm,
        diag_penalty=diag_penalty, angle_penalty=angle_penalty,
        graph_smooth_iters=graph_smooth_iters, min_radius_mm=min_radius_mm,
        allow_bridge_extra_vox=allow_bridge_extra_vox, post_smooth_radius_vox=post_smooth_radius_vox,
        do_geom_growth=False, do_surface_close=False
    )
    print("[done] GraphCut + cleanup + LMT-protect + branch labeling")
    return out_img


# ---- sample ----
# if __name__ == "__main__":
#     I = Path("./data/raw_CT/14_geo_0000.nii")
#     P = Path("./data/probs/14_fgprob.nii.gz")
#     M0 = Path("./data/unet_seg/14_geo.nii.gz")
#     OUT_BASE = Path("./output/14_gc")

#     params = dict(
#         dilate_vox_mask=4, dilate_vox_skel=1, fg_erode_vox=2, bg_shell_vox=2, bg_shell_mm=1.5,
#         neighborhood=6, k_diag=0.6, sigma_x=0.9,
#         lam=7.0, temp=0.9, sigma_I=35.0,
#         alpha_dir=0.4, alpha_V=0.3, alpha_E=0.8,
#         local_norm_win=7, v_clip_q=0.95,
#         L_loop_mm=3.0, R_thin_mm=0.8, L_spur_mm=6.0, diag_penalty=1.0, angle_penalty=0.5,
#         graph_smooth_iters=2, min_radius_mm=0.8, allow_bridge_extra_vox=1.5, post_smooth_radius_vox=1,
#     )
#     refine_segment_and_label(I, P, M0, OUT_BASE, params)

if __name__ == "__main__":
    num = [2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18]
    for n in num:
        n_str=str(n)
        I = Path(f"./data/raw_CT/{n_str}_geo_0000.nii")
        P = Path(f"./data/probs_ensemble/{n_str}_prob_max.nii.gz")

        M0 = make_M0_from_prob(P, I, out_path=f"./data/unet_ensemble/{n}_geo.nii.gz")



        OUT_BASE = Path(f"./output/{n_str}")
        params = dict(
            dilate_vox_mask=3, dilate_vox_skel=1, fg_erode_vox=2, bg_shell_vox=1, bg_shell_mm=2.0,
            neighborhood=26, k_diag=0.9, sigma_x=1.0,
            lam=7.0, temp=1.0, sigma_I=30.0,
            alpha_dir=0.45, alpha_V=0.45, alpha_E=1.2,
            local_norm_win=7, v_clip_q=0.95,
            L_loop_mm=3.0, R_thin_mm=0.8, L_spur_mm=4.0, diag_penalty=1.0, angle_penalty=0.5,
            graph_smooth_iters=2, min_radius_mm=0.8, allow_bridge_extra_vox=1.5, post_smooth_radius_vox=1,keep_topk=2,
        )
        print(f"Processing case {n}...")
        refine_segment_and_label(I, P, M0, OUT_BASE, params)