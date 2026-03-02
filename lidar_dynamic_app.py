import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from scipy.ndimage import gaussian_filter1d
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import A4
import tempfile
from matplotlib.backends.backend_pdf import PdfPages
import io


# ==========================================
# CONFIGURATION
# ==========================================
HEADER_BYTES = 4096
BIN_WIDTH_M = 15.0
OVERLAP_BINS = 200
DTYPE = np.int16

PROFILE_FIG = (3.5, 5)
CURTAIN_FIG = (6, 3)
DPI = 100

# ==========================================
# DATA I/O
# ==========================================
def read_00c(file):
    file.seek(0)
    file.read(HEADER_BYTES)
    raw = np.frombuffer(file.read(), dtype=DTYPE).astype(float)
    return raw

def auto_reshape(raw):
    length = len(raw)
    possible_bins = []
    for b in range(256, 6000):
        if length % b == 0:
            possible_bins.append(b)

    if len(possible_bins) == 0:
        raise ValueError("Cannot determine bin size. File may be corrupted.")
    realistic = [b for b in possible_bins if 800 <= b <= 4000]
    if realistic:
        bins = realistic[0]
    else:
        bins = possible_bins[0]
    profiles = length // bins
    return raw.reshape(profiles, bins)


def height_axis(n):
    return np.arange(n) * BIN_WIDTH_M

# ==========================================
# CORE PHYSICAL PROCESSING
# ==========================================
def background_subtract(p):
    bg = np.mean(p[:, -int(0.1*p.shape[1]):], axis=1, keepdims=True)
    return p - bg

def apply_overlap_mask(p):
    p[:, :OVERLAP_BINS] = np.nan
    return p

def range_correct(p, h):
    r = h.copy()
    r[r == 0] = np.nan
    rc = p * r**2
    rc[rc <= 0] = np.nan
    return rc

def molecular_backscatter(height):
    kB = 1.380649e-23
    sigma = 5.45e-32
    P0 = 101325
    T0 = 288.15
    H = 8000.0
    P = P0 * np.exp(-height / H)
    T = T0 - 6.5 * (height / 1000.0)
    T = np.clip(T, 200, None)
    N = P / (kB * T)
    beta_m = (N * sigma) / (4 * np.pi)
    return beta_m

def total_backscatter(signal, height):
    rc = signal * (height**2)
    ref_mask = (height > 8000) & (height < 10000)
    ref_signal = np.nanmean(rc[ref_mask])
    beta_ref = 1e-7
    calibration = beta_ref / ref_signal
    beta_total = rc * calibration
    return beta_total

def aerosol_backscatter(signal, height):
    beta_total = total_backscatter(signal, height)
    beta_m = molecular_backscatter(height)
    beta_a = beta_total - beta_m
    beta_a[beta_a < 0] = 0
    return beta_a, beta_total, beta_m

def detect_layers(beta_a, height):
    threshold = np.nanmean(beta_a) + 2*np.nanstd(beta_a)
    layers = height[beta_a > threshold]
    if len(layers) == 0:
        return None
    return layers.min(), layers.max()

def compute_snr(raw_profile):
    noise_region = raw_profile[int(len(raw_profile)*0.9):]
    noise = np.nanstd(noise_region)
    if noise <= 0:
        noise = 1e-10
    snr = raw_profile / noise
    snr[snr < 0] = 0
    return snr

def gradient_log(rc, h):
    rc = np.where(rc <= 0, 1e-10, rc)
    log_rc = np.log(rc)
    smooth = gaussian_filter1d(log_rc, sigma=3)
    grad = np.abs(np.gradient(smooth, h))
    grad = grad / np.nanmax(grad)
    return grad

# ==========================================
# CLOUD & BOUNDARY LAYER DETECTION
# ==========================================
def cloud_mask(rc_all, percentile=97):
    threshold = np.nanpercentile(rc_all, percentile)
    return rc_all > threshold

def boundary_layer_height(grad, h):
    idx = np.argmax(grad)
    return h[idx]

# ==========================================
# EXTINCTION RETRIEVAL
# ==========================================
def extinction_klett(rc, h):
    rc = np.where(rc <= 0, 1e-10, rc)
    log_rc = np.log(rc)
    smooth = gaussian_filter1d(log_rc, sigma=5)
    dlog = np.gradient(smooth, h)
    alpha = -0.5 * dlog
    ref_idx = int(len(h) * 0.8)
    alpha = alpha - np.nanmean(alpha[ref_idx:])
    alpha[alpha < 0] = 0
    return alpha


def compute_aod(extinction, height):

    extinction = np.array(extinction, dtype=np.float64)
    height = np.array(height, dtype=np.float64)
    # Replace invalid values with 0 instead of removing
    extinction = np.where(np.isfinite(extinction), extinction, 0.0)
    height = np.where(np.isfinite(height), height, np.nan)
    # Physical constraint
    extinction = np.where(extinction > 0, extinction, 0.0)
    height_km = height / 1000.0
    extinction_km = extinction * 1000.0
    dz = np.gradient(height_km)
    aod_profile = np.cumsum(extinction_km * dz)
    aod_profile = np.where(np.isfinite(aod_profile), aod_profile, np.nan)
    column_aod = np.nanmax(aod_profile)
    return aod_profile, column_aod


def generate_pdf(h, raw_profile, bg_profile, rc_mean, snr_profile, ext_profile, h_ext):
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        def add_plot(x, y, xlabel, ylabel, title):
            fig, ax = plt.subplots(figsize=(4,5), dpi=150)
            ax.plot(x, y)
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
        add_plot(raw_profile, h, "Counts", "Height (m)", "Raw Profile")
        add_plot(bg_profile, h, "Counts", "Height (m)", "Background Subtracted")
        add_plot(rc_mean, h, "Range² Signal", "Height (m)", "Range² Corrected Mean")
        add_plot(snr_profile, h, "SNR", "Height (m)", "Signal-to-Noise Ratio")
        add_plot(ext_profile, h_ext, "Extinction Coefficient", "Height (m)", "Extinction Profile")
    buffer.seek(0)
    return buffer

# ==========================================
# STREAMLIT UI
# ==========================================
import matplotlib as mpl
mpl.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.titlesize": 11,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False
})

st.set_page_config(layout="wide")
st.title("EARLINET-Style Advanced LiDAR Processing Dashboard")

file = st.file_uploader("Upload .00C File", type=["00C", "bin", "dat"])

if file:
    raw = read_00c(file)
    data = auto_reshape(raw)
    h = height_axis(data.shape[1])
    st.success(f"{data.shape[0]} Profiles Loaded | {data.shape[1]} Bins")

    st.sidebar.header("Global Controls")
    profile_idx = st.sidebar.slider("Select Profile", 0, data.shape[0]-1, 0)
    height_min, height_max = st.sidebar.slider("Height Range (m)", float(h[0]), float(h[-1]), (float(h[0]), float(h[-1])))
    zoom_percentile = st.sidebar.slider("Curtain Intensity Percentile", 90, 100, 99)
    height_mask = (h >= height_min) & (h <= height_max)

    # Step 1
    with st.expander("Step 1 — Raw Signal Inspection", expanded=True):
        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(3.2, 4), dpi=120)
            ax.semilogx(data[profile_idx][height_mask], h[height_mask])
            ax.set_xlabel("Photon Counts")
            ax.set_ylabel("Height (m)")
            ax.set_title("Raw Profile")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with col2:
            fig, ax = plt.subplots(figsize=(5, 2.5), dpi=120)
            vmax = np.percentile(data, zoom_percentile)
            ax.imshow(np.log10(np.clip(data, 10, vmax)).T, origin="lower", aspect="auto", extent=[0, data.shape[0], 0, h[-1]], cmap="turbo")
            ax.set_ylim(height_min, height_max)
            ax.set_xlabel("Profile Index")
            ax.set_ylabel("Height (m)")
            ax.set_title("Raw Curtain (log10)")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    # Step 2
    bg = background_subtract(data)
    rc_all = np.array([range_correct(p, h) for p in bg])
    rc_mean = np.nanmean(rc_all, axis=0)
    beta_m = molecular_backscatter(h)

    with st.expander("Step 2 -- Background Subtraction & Range-squared Correction"):
        col3, col4 = st.columns(2)
        with col3:
            fig, ax = plt.subplots(figsize=(3.2, 4), dpi=120)
            ax.plot(bg[profile_idx][height_mask], h[height_mask])
            ax.set_title("Background-Subtracted Signal")
            ax.set_xlabel("Counts")
            ax.set_ylabel("Height (m)")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with col4:
            fig, ax = plt.subplots(figsize=(3.2, 4), dpi=120)
            ax.plot(rc_mean[height_mask], h[height_mask])
            ax.set_title("Range-squared Corrected Mean")
            ax.set_xlabel("a.u.")
            ax.set_ylabel("Height (m)")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    # Step 3 - Molecular
    beta_m = molecular_backscatter(h)
    with st.expander("Step 3 -- Molecular Backscattering Coefficient"):
        col5, col6 = st.columns(2)
        with col5:
            fig, ax = plt.subplots(figsize=(3,4))
            ax.plot(beta_m, h, linewidth=2)
            ax.set_xlabel("Molecular Backscatter Coefficient (m^-1 sr^-1)")
            ax.set_ylabel("Height (km)")
            ax.set_title("Vertical Molecular Backscatter Profile")
            ax.grid(alpha=0.3)
            st.pyplot(fig)
            plt.close(fig)
            st.metric(label="Molecular Backscatter", value=f"{beta_m[0]:.3e}")
        with col6:
            fig, ax = plt.subplots(figsize=(3,4))
            ax.plot(rc_mean/np.nanmax(rc_mean), h, label="Measured")
            ax.plot(beta_m/np.nanmax(beta_m), h, label="Molecular")
            ax.legend()
            ax.set_title("Measured vs Molecular")
            st.pyplot(fig)
            plt.close(fig)

    # Step 3 - SNR
    snr = compute_snr(bg[0])
    grad = gradient_log(rc_mean, h)
    blh = boundary_layer_height(grad, h)

    with st.expander("Step 3 -- SNR & Gradient Diagnostics"):
        col7, col8 = st.columns(2)
        with col7:
            fig, ax = plt.subplots(figsize=(3.2, 4), dpi=120)
            ax.plot(snr[height_mask], h[height_mask])
            ax.set_title("Signal-to-Noise Ratio")
            ax.set_xlabel("SNR")
            ax.set_ylabel("Height (m)")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
        with col8:
            fig, ax = plt.subplots(figsize=(3.2, 4), dpi=120)
            ax.plot(grad[height_mask], h[height_mask])
            ax.set_title("Vertical Gradient Strength")
            ax.set_xlabel("|d/dz log(S)|")
            ax.set_ylabel("Height (m)")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.info(f"Estimated Boundary Layer Height: {int(blh)} m")

    # Step 4 - Backscatter
    beta_a, beta_total, beta_m = aerosol_backscatter(rc_mean, h)
    
    with st.expander("Step 4 -- Backscatter Profile"):
        fig, ax = plt.subplots(figsize=(5,7))
        ax.plot(beta_total, h, label="Total Beta", linewidth=2)
        ax.plot(beta_m, h, label="Molecular Beta_m", linestyle="--")
        ax.plot(beta_a, h, label="Aerosol Beta_a", linewidth=2)
        ax.set_xlabel("Backscatter (m^-1 sr^-1)")
        ax.set_ylabel("Height (m)")
        ax.set_title("Backscatter Profile")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)
        layer = detect_layers(beta_a, h)
        if layer:
            st.success(f"Aerosol layer detected between {layer[0]:.0f} m and {layer[1]:.0f} m")
        else:
            st.info("No significant aerosol layer detected")
    
    # Step 5 - Cloud
    cloud = cloud_mask(rc_all)
    with st.expander("Step 5 -- Cloud Detection"):
        fig, ax = plt.subplots(figsize=(5, 2.5), dpi=120)
        ax.imshow(cloud.T, origin="lower", aspect="auto", extent=[0, cloud.shape[0], 0, h[-1]], cmap="gray_r")
        ax.set_ylim(height_min, height_max)
        ax.set_xlabel("Profile Index")
        ax.set_ylabel("Height (m)")
        ax.set_title("Cloud Mask Curtain")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # Step 6 - Extinction
    extinction = extinction_klett(rc_mean, h)
    valid = np.isfinite(extinction) & (extinction > 0)
    with st.expander("Step 6 -- Extinction Coefficient Retrieval"):
        fig, ax = plt.subplots(figsize=(3.2, 4), dpi=120)
        ax.plot(extinction[valid & height_mask], h[valid & height_mask], linewidth=2)
        ax.set_xlabel("Extinction Coefficient (a.u.)")
        ax.set_ylabel("Height (m)")
        ax.set_title("Extinction Profile")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # STEP 7 - T-M, A+M, AOD Analysis (NEW)
    aod_profile, column_aod = compute_aod(extinction, h)
    au_height_threshold = blh
    au_mask = h > au_height_threshold
    au_profile = np.where(au_mask, beta_a, np.nan)

    with st.expander("Step 7 -- T-M, A+M, AU & AOD Analysis"):
        col9, col10, col11, col12 = st.columns(4)

        with col9:
            # T-M = Aerosol Backscatter (log scale)
            fig, ax = plt.subplots(figsize=(3.2, 4), dpi=120)
            valid_mask = height_mask & (beta_a > 0)
            ax.semilogy(beta_a[valid_mask], h[valid_mask], linewidth=2, color='green')
            ax.set_xlabel("Aerosol Backscatter (m^-1 sr^-1)")
            ax.set_ylabel("Height (m)")
            ax.set_title("T-M (Total - Molecular)\n= Aerosol Backscatter")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.metric(label="T-M (Aerosol Backscatter)", value=f"{np.nanmax(beta_a):.3e}")

        with col10:
            # A+M = Total Backscatter (log scale)
            fig, ax = plt.subplots(figsize=(3.2, 4), dpi=120)
            valid_mask = height_mask & (beta_total > 0)
            ax.semilogy(beta_total[valid_mask], h[valid_mask], linewidth=2, color='blue')
            ax.set_xlabel("Total Backscatter (m^-1 sr^-1)")
            ax.set_ylabel("Height (m)")
            ax.set_title("A+M (Aerosol + Molecular)\n= Total Backscatter")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.metric(label="A+M (Total Backscatter)", value=f"{np.nanmax(beta_total):.3e}")

        with col11:
            # AU = Aerosol Upper
            fig, ax = plt.subplots(figsize=(3.2, 4), dpi=120)
            valid_mask = height_mask & (au_profile > 0)
            ax.semilogy(au_profile[valid_mask], h[valid_mask], linewidth=2, color='purple')
            ax.set_xlabel("Aerosol Upper (m^-1 sr^-1)")
            ax.set_ylabel("Height (m)")
            ax.set_title(f"AU (Aerosol Upper)\nAbove {int(blh)} m")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            st.metric(label="AU (Mean Above BL)", value=f"{np.nanmean(beta_a[h > blh]):.3e}" if np.any(h > blh) else "N/A")

        with col12:
            # AOD
            fig, ax = plt.subplots(figsize=(3.2, 4), dpi=120)
            ax.plot(aod_profile[height_mask], h[height_mask], linewidth=2, color='red')
            ax.set_xlabel("Aerosol Optical Depth (AOD)")
            ax.set_ylabel("Height (m)")
            ax.set_title("AOD Profile\n(Integrated Extinction)")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)
            column_aod = aod_profile[-1] if len(aod_profile) > 0 else 0.0
            st.metric(label="Columnar AOD", value=f"{column_aod:.4f}")

    st.success("Processing Completed -- All Physical Steps Applied")
    
# PDF Export
st.markdown("---")
st.subheader("Export Report")
if st.button("Generate Full PDF Report"):
    ext, h_ext = extinction(rc_mean, h)
    pdf_buffer = generate_pdf(h, data[profile_idx], bg[profile_idx], rc_mean, snr, ext, h_ext)
    st.download_button(label="Download LiDAR Processing Report", data=pdf_buffer, file_name="LiDAR_Report.pdf", mime="application/pdf")
