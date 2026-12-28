import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


#----------------------------HPLC UTILS-------------------------------------------

#Plotting raw chromatograms:

def plot_chrom_single(plot_df, title=""):
    fig, ax = plt.subplots(figsize=(6, 3))

    # Column 0 = X (Time), Column 1 = Y (Intensity)
    ax.plot(plot_df.iloc[:, 0], plot_df.iloc[:, 1])

    # Pull labels directly from the dataframe headers
    ax.set_xlabel(plot_df.columns[0])
    ax.set_xlim(0,15)
    ax.set_ylabel(plot_df.columns[1])
    ax.set_title(title)

    return fig, ax

def plot_chrom_multiple(data_dict, channel, title="Chromatogram Overlay"):
    fig, ax = plt.subplots(figsize=(6,3))

    # Loop over every metabolite and its dataframe
    for metabolite_name, df in data_dict.items():
        # Extract the specific channel and drop NaNs
        chrom_df = df[channel].dropna()

        # Plot X (Time) vs Y (Intensity) with the metabolite as the label
        ax.plot(
            chrom_df.iloc[:, 0], chrom_df.iloc[:, 1], label=metabolite_name
        )

    # Use the column names from the last plotted dataframe for axis labels
    ax.set_xlabel(chrom_df.columns[0])
    ax.set_xlim(0,20)
    ax.set_ylabel(chrom_df.columns[1])
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")  
    ax.grid(True, linestyle="--", alpha=0.5)

    return fig, ax


#Plotting calibration curve:

def plot_calib(calib_pool, df_peaks, title=""):
    if calib_pool.empty or df_peaks.empty:
        return None, None, pd.DataFrame(), pd.DataFrame()

    fig, ax = plt.subplots(figsize=(8, 4.5))

    calib_results = []
    all_points = []

    for _, row in df_peaks.iterrows():
        met, target_rt = row["Metabolite"], row["R.Time (min)"]

        # 1. Match peaks within retention time window (± 0.15 min)
        matches = calib_pool[
            np.abs(calib_pool["R.Time"] - target_rt) < 0.2
        ].copy()

        if matches.empty:
            print(f"No peaks matched for {met} at RT ~ {target_rt:.2f}")
            continue

        # Sort all replicate points by concentration
        curve = matches.sort_values("Conc").reset_index(drop=True)

        x = curve["Conc"].values
        y = curve["Area"].values

        if len(x) >= 2:
            # 2. Linear regression
            slope, intercept = np.polyfit(x, y, 1)

            # 3. Calculate R² and fitted points
            y_pred = slope * x + intercept
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 1.0

            # 4. Plot points and regression line
            (point,) = ax.plot(x, y, "o", label=f"{met} (R²={r2:.4f})")
            ax.plot(x, y_pred, "--", color=point.get_color(), alpha=0.6)

            # 5. Store Equation summary
            calib_results.append(
                {
                    "Metabolite": met,
                    "Target_RT (min)": target_rt,
                    "Points_Count": len(x),
                    "Slope": slope,
                    "Intercept": intercept,
                    "R2": r2,
                }
            )

            # 6. Store EXACT XY Coordinates & Diagnostic Data
            for i in range(len(x)):
                all_points.append(
                    {
                        "Metabolite": met,
                        "Conc (g/L) [X]": x[i],
                        "Area [Y]": y[i],
                        "Measured_RT": curve.loc[i, "R.Time"],
                        "Target_RT": target_rt,
                        "RT_Diff (min)": round(
                            curve.loc[i, "R.Time"] - target_rt, 3
                        ),
                        "Fitted_Area": y_pred[i],
                        "Residual": y[i] - y_pred[i],
                    }
                )

    ax.set_xlabel("Concentration (g/L)")
    ax.set_ylabel("Peak Area")
    ax.set_title(title)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.5)

    df_equations = pd.DataFrame(calib_results)
    df_points = pd.DataFrame(all_points)

    return fig, ax, df_equations, df_points
