import pandas as pd
import numpy as np
import yaml
import io
import os
from yaml.nodes import ScalarNode, SequenceNode, MappingNode
import cobra
from cobra.flux_analysis import pfba
import warnings
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

#----------------------------HPLC UTILS-------------------------------------------
#Data loading and organisation
def open_file(file):

    # 1. Your list of sections to extract
    sections_to_get = [
        "Peak Table(Detector A)",
        "Peak Table(PDA-Ch1)",
        "LC Chromatogram(Detector A-Ch1)",
        "PDA Multi Chromatogram(Ch1)"
    ]

    # 2. Read file and split by sections
    with open(file, "r", encoding="utf-8", errors="ignore") as f:
        raw_sections = f.read().split("\n[") #split into separate chunks every time a line break followed by open bracket

    dataframes = {}

    # 3. Parse only the requested sections
    for sec in raw_sections:
        lines = sec.strip().split("\n")
        title = lines[0].replace("[", "").replace("]", "").strip()

        if title in sections_to_get:
            # Find where table header starts (contains tab-separated column names)
            # For chromatograms it's 'R.Time (min)', for peak tables it's 'Peak#' or 'ID#'
            header_idx = next(
                i
                for i, line in enumerate(lines)
                if any(k in line for k in ["R.Time (min)", "Peak#", "ID#"])
            )

            # Read directly into a dataframe
            table_str = "\n".join(lines[header_idx:])
            df_sec = pd.read_csv(io.StringIO(table_str), sep="\t")

            dataframes[title] = df_sec

    # 4. Concatenate along columns with a 2-level MultiIndex (Page Title, Column Name)
    final_df = pd.concat(dataframes, axis=1)
    return final_df



def combine_results(folder_path, metabolites, calibration=False):
    dataset={}
    for file in folder_path.glob("*.txt"): #searches folder and grabs files that match a pattern.
        filename=file.name
        #print(f"Processing {filename}")
        skip=False
        for metabolite in metabolites:
            if metabolite.lower() in filename.lower():
                if calibration==False:
                    skip=True
                    continue
                dataset[metabolite]=open_file(file)
                print(f"matched {filename} -> {metabolite}")
        if calibration==False and skip == False:
            shortname="_".join(filename.split("_")[1:3])
            dataset[shortname]=open_file(file)
            print(f"matched {filename} -> {shortname}")
    return dataset


#Calibration:

def get_df_peaks(standards_data,ACTIVE_CHANNEL,MIN_AREA_THRESHOLD):
    """Grab the calibration retention time for each 2g/L pure standard."""
    records = []

    for fname, df in standards_data.items():
        tbl = df.get(ACTIVE_CHANNEL)
        if tbl is None or tbl.empty:
            continue

        # Fast vectorized filter: RT > 6.3 min (+ UV area threshold if UV)
        mask = (tbl["R.Time"] > 6.3) & (tbl["Area"] > MIN_AREA_THRESHOLD)
        valid = tbl[mask]

        if not valid.empty:
            best_idx = valid["Area"].idxmax()
            records.append({
                "Metabolite": fname.split("_")[0],
                "R.Time (min)": float(valid.at[best_idx, "R.Time"]),
                "Area": float(valid.at[best_idx, "Area"])
            })

    if not records:
        return pd.DataFrame(columns=["Metabolite", "R.Time (min)"])

    return pd.DataFrame(records).sort_values("R.Time (min)").reset_index(drop=True)


def extract_calibration_df(data_dict,ACTIVE_CHANNEL):
    """Combines all calibration runs into one vectorised table in a single pass."""
    frames = []

    for fname, df in data_dict.items():
        tbl = df.get(ACTIVE_CHANNEL)
        if tbl is None or tbl.empty:
            continue
        try:
            conc = float(fname.split("_")[0])
        except (IndexError, ValueError):
            continue

        # Slice target columns and attach concentration
        sub = tbl[["R.Time", "Area"]].dropna().copy()
        sub["Conc"] = conc
        frames.append(sub)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


#Conversion of sample area to conc.

def RID_to_concentration(metabolite,area, CHANNEL="RID"):
    """Convert RID peak area to concentration using calibration equations."""
    calib_file = f"data/calibration_equations_{CHANNEL}.csv"

    df_calib = pd.read_csv(calib_file)

    # Find the metabolite's calibration parameters
    row = df_calib[df_calib["Metabolite"] == metabolite]

    slope = row["Slope"].values[0]
    intercept = row["Intercept"].values[0]
    return (area - intercept) / slope if slope != 0 else np.nan




#----------------------------MATLAB YAML LOADER-------------------------------------------


#Define custom loader to handle MATLAB's empty !!omap scalars
class MatlabYamlSafeLoader(yaml.SafeLoader):
    pass

def custom_omap_constructor(loader, node):
    """Safely handle MATLAB/RAVEN's malformed empty !!omap scalars."""
    if isinstance(node, ScalarNode):
        return {}  # Return empty dictionary if it's an empty scalar
    elif isinstance(node, MappingNode):
        return loader.construct_mapping(node)
    elif isinstance(node, SequenceNode):
        # Normal omap: list of single-key dicts -> combine into a single dict
        pairs = []
        for subnode in node.value:
            pairs.extend(loader.construct_pairs(subnode))
        return dict(pairs)
    return {}

# Register the constructor for standard YAML omap tags
MatlabYamlSafeLoader.add_constructor('tag:yaml.org,2002:omap', custom_omap_constructor)
MatlabYamlSafeLoader.add_constructor('!omap', custom_omap_constructor)

#----------------------------MODEL INSPECTION & EDITING-------------------------------------------


def inspect_data(file_path):
    df = pd.read_csv(file_path, sep="\t")
    print(f"{file_path.name}: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"columns: {list(df.columns)}")
    display(df.head(10))
    return df

def inspect_differences(model_list):
    for phase in ["exp", "nlim"]:
        m_pool, m_prot = model_list[f"{phase}_pool"], models[f"{phase}_prot"]
        print(f"\n{phase.upper()} BOUND DIFFERENCES (excluding usage_prot_*)")
        for r in m_prot.reactions:
            if r.id.startswith("usage_prot_"):
                continue
            b_pool = m_pool.reactions.get_by_id(r.id).bounds
            if b_pool != r.bounds:
                print(f"{r.id:20s} | {r.name[:35]:35s} | pool: {b_pool} -> prot: {r.bounds}")

def apply_export_bounds(m, obs_exports, open_inorganic_exchanges, tol=0.0):
    allowed = open_inorganic_exchanges | set(obs_exports.keys())

    # Close all other unmeasured organic exports
    for rxn in m.exchanges:
        if rxn.id not in allowed and rxn.upper_bound > 0:
            rxn.upper_bound = 0.0

    # Bound the specified exports
    for rid, val in obs_exports.items():
        if rid not in m.reactions:
            print(f"Reaction {rid} not found in model, skipping constraint...")
            continue
        if val == 0.0:
            m.reactions.get_by_id(rid).bounds = (0.0, 0.0)
        else:
            lb, ub = val * (1.0 - tol), val * (1.0 + tol)
            m.reactions.get_by_id(rid).bounds = (float(min(lb, ub)), float(max(lb, ub)))


def patch_polyol_and_akg(m):
    pi_c = [x for x in m.reactions.get_by_id("xMAINTENANCE").products if x.id not in {"m143", "m10"}][0]
    get = m.metabolites.get_by_id

    # 1. F6P + H2O -> D-fructose + Pi (feeds D-mannitol)
    r1 = cobra.Reaction("F6PP_c", lower_bound=0.0, upper_bound=1000.0)
    r1.add_metabolites({get("m166"): -1.0, get("m32"): -1.0, get("m458"): 1.0, pi_c: 1.0})

    # 2. Xu5P + H2O -> D-xylulose + Pi (feeds D-arabinitol)
    r2 = cobra.Reaction("XU5PP_c", lower_bound=0.0, upper_bound=1000.0)
    r2.add_metabolites({get("m938"): -1.0, get("m32"): -1.0, get("m1015"): 1.0, pi_c: 1.0})

    # 3. D-arabinitol transport & export
    darab_e = cobra.Metabolite("m1823_e", name="D-arabinitol", compartment="e")
    r3 = cobra.Reaction("DARABt", lower_bound=0.0, upper_bound=1000.0)
    r3.add_metabolites({get("m1823"): -1.0, darab_e: 1.0})
    r4 = cobra.Reaction("EXC_OUT_Darabinitol", lower_bound=0.0, upper_bound=1000.0)
    r4.add_metabolites({darab_e: -1.0})

    m.add_reactions([r1, r2, r3, r4])
    m.reactions.get_by_id("1586").bounds = (0.0, 1000.0)  # open 2-oxoglutarate
    return m


#----------------------------MODEL PROTEOME ANALYSES-------------------------------------------

def solve_minenzyme(phase, models, obs_exports, open_inorganic_exchanges):
    """Minimum total enzyme usage (pFBA) at >=99.9% max growth, independent of sigma & f."""
    m = models[f"{phase}_pool"].copy()
    apply_export_bounds(m, obs_exports[phase], open_inorganic_exchanges, tol=0.0)
    m.reactions.get_by_id("1672").bounds = (0.0, 1000.0)
    cap = -m.reactions.get_by_id("prot_pool_exchange").lower_bound
    with m:
        m.objective = "xBIOMASS"
        m.reactions.get_by_id("xBIOMASS").lower_bound = 0.999 * m.slim_optimize()
        m.objective, m.objective_direction = "prot_pool_exchange", "max"
        sol = pfba(m)
        e_min = -sol.fluxes["prot_pool_exchange"]
    usage = pd.Series({
        r.id.replace("usage_prot_", ""): abs(sol.fluxes[r.id])
        for r in m.reactions if r.id.startswith("usage_prot_")
    })
    return usage, e_min, cap, m, sol


#----------------------------MODEL FLUX ANALYSES-------------------------------------------


def run_fseof(model, prod_target_rxn, bio_rxn="xBIOMASS", n_steps=16, filter_complex_rxns=True):
    m = model.copy()
    m.reactions.get_by_id(prod_target_rxn).bounds = (0.0, 1000.0)
    m.reactions.get_by_id(bio_rxn).lower_bound = 0.0

    valid_rxn_ids = [
        r.id for r in m.reactions
        if not r.id.startswith(("usage_prot_", "draw_prot_", "prot_pool", "arm_"))
        and r.gene_reaction_rule.strip()
        and "standard" not in r.gene_reaction_rule.lower()
    ]

    # Baseline (pFBA at max biomass) & 90% max theoretical target
    m.objective = bio_rxn
    try:
        ini_target = pfba(m).fluxes[prod_target_rxn]
    except Exception:
        ini_target = m.optimize().fluxes[prod_target_rxn]

    m.objective = prod_target_rxn
    try:
        max_target = pfba(m).fluxes[prod_target_rxn] * 0.9
    except Exception:
        max_target = m.optimize().fluxes[prod_target_rxn] * 0.9

    if max_target - ini_target <= 1e-6:
        print(f"[{m.id}] No feasible scan range for {prod_target_rxn} ({ini_target:.4f} -> {max_target:.4f}).")
        return pd.DataFrame()

    alpha = np.linspace(ini_target, max_target, num=n_steps)
    cols, used_alpha = [], []
    for val in alpha:
        with m:
            m.reactions.get_by_id(prod_target_rxn).bounds = (float(val), float(val))
            m.objective = bio_rxn
            try:
                cols.append(pfba(m).fluxes.reindex(valid_rxn_ids).values)
                used_alpha.append(val)
            except Exception:
                continue

    if len(cols) < 3:
        print(f"[{m.id}] Fewer than 3 feasible steps for {prod_target_rxn}.")
        return pd.DataFrame()

    df_v = pd.DataFrame(np.column_stack(cols), index=valid_rxn_ids)
    df_v = df_v.loc[(np.abs(df_v.values) > 1e-9).any(axis=1)]

    if filter_complex_rxns:
        keep = [
            rid for rid in df_v.index
            if not any(tok in m.reactions.get_by_id(rid).gene_reaction_rule.lower()
                       for tok in (" and ", "and ", " and"))
        ]
        df_v = df_v.loc[keep]

    span = used_alpha[-1] - used_alpha[0]
    is_gurobi = "gurobi" in m.solver.interface.__name__.lower()
    tol_step = 1e-12 if is_gurobi else 1e-9

    targets = []
    for rxn_id in df_v.index:
        raw = df_v.loc[rxn_id].values
        abs_f = np.abs(raw)
        diffs = np.diff(abs_f)
        asc  = np.all(diffs >= -tol_step) and (abs_f[-1] - abs_f[0] > 1e-6)
        desc = np.all(diffs <=  tol_step) and (abs_f[0] - abs_f[-1] > 1e-6)
        if asc or desc:
            action = "OE" if asc else ("KO" if abs_f[-1] < 1e-9 else "KD")
            r_obj = m.reactions.get_by_id(rxn_id)
            targets.append({
                "rxn_id": rxn_id, "name": r_obj.name,
                "slope": abs(abs_f[-1] - abs_f[0]) / span,
                "action": action, "grRule": r_obj.gene_reaction_rule,
            })
    if not targets:
        return pd.DataFrame()
    df_t = pd.DataFrame(targets).sort_values("slope", ascending=False).reset_index(drop=True)
    
    q75 = df_t["slope"].quantile(0.75, interpolation="midpoint")
    return df_t[df_t["slope"] > q75].reset_index(drop=True)


def calculate_fcc_kcat(model, target_rxn, Qa=None, relax_substrate=False):
    m = model.copy()
    if Qa is None:
        Qa = 1.001 if "gurobi" in m.solver.interface.__name__.lower() else 1.01

    m.reactions.get_by_id(target_rxn).bounds = (0.0, 1000.0)
    if relax_substrate:
        m.reactions.get_by_id("1808").lower_bound = -1000.0  # free glycerol so enzyme bounds limit flux
        m.reactions.get_by_id("1672").bounds = (0.0, 1000.0)

    m.objective = target_rxn
    sol_ref = m.optimize()
    target_ref = sol_ref.objective_value
    if sol_ref.status != "optimal" or target_ref <= 1e-9:
        raise ValueError(f"[{m.id}] Infeasible or zero baseline flux for {target_rxn}.")

    pool_rxn = m.reactions.get_by_id("prot_pool_exchange")
    pool_used = -sol_ref.fluxes["prot_pool_exchange"]
    pool_cap  = -pool_rxn.lower_bound
    print(f"[{m.id}] {target_rxn} | ref={target_ref:.4f} | pool={pool_used:.2f}/{pool_cap:.2f} mg/gDCW")

    kcat_targets = [
        {"rxn_id": r.id, "rxn_name": r.name, "met": mt,
         "enz_id": mt.id.replace("prot_", ""), "orig_coeff": coeff}
        for r in m.reactions
        if not r.id.startswith(("usage_prot_", "draw_prot_", "prot_pool", "arm_"))
        for mt, coeff in r.metabolites.items()
        if mt.id.startswith("prot_") and coeff < 0
    ]

    raw_fccs = []
    for item in tqdm(kcat_targets, desc=f"FCC {m.id}"):
        rxn, mt, orig = m.reactions.get_by_id(item["rxn_id"]), item["met"], item["orig_coeff"]
        rxn.add_metabolites({mt: orig / Qa}, combine=False)
        t_pert = m.slim_optimize()
        rxn.add_metabolites({mt: orig}, combine=False)
        fcc = (t_pert - target_ref) / (target_ref * (Qa - 1.0)) if np.isfinite(t_pert) else 0.0
        raw_fccs.append(max(0.0, fcc))

    df_fcc = pd.DataFrame(kcat_targets).drop(columns=["met", "orig_coeff"])
    df_fcc["raw_FCC"] = raw_fccs
    tot = df_fcc["raw_FCC"].sum()
    df_fcc["FCC"] = df_fcc["raw_FCC"] / tot if tot > 1e-12 else 0.0
    return df_fcc.sort_values("FCC", ascending=False).reset_index(drop=True)

