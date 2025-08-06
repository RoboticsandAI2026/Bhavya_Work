import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import os
from tensorflow.keras.models import load_model
from skimage.exposure import rescale_intensity
import matplotlib.gridspec as gridspec
import tempfile

# === Configuration ===
DATA_PATH = "/IBMSTORAGE/users/bair07/gen_ai/EO1H1440532009333110KE/"
PATCH_PATH = "/IBMSTORAGE/users/bair07/gen_ai/EO1H1440532009333110KE/patch_samples/"
MODEL_PATH = "/IBMSTORAGE/users/bair07/gen_ai/deforestation_model/final_model.keras"
RGB_INDICES = [2, 1, 0]  # R, G, B indices

# === Helper functions ===
@st.cache_resource
def load_deforestation_model():
    """Load the keras model - renamed to avoid recursion"""
    return load_model(MODEL_PATH)

def enhance_image(img_array):
    enhanced = np.zeros_like(img_array, dtype=np.float32)
    for i in range(img_array.shape[2]):
        channel = img_array[:, :, i]
        p2, p98 = np.percentile(channel, 2), np.percentile(channel, 98)
        enhanced[:, :, i] = rescale_intensity(channel, in_range=(p2, p98), out_range=(0, 1))
    return enhanced

def load_patches(num_samples=5):
    forest_patches, deforest_patches = [], []
    
    forest_dir = os.path.join(PATCH_PATH, "forested")
    deforest_dir = os.path.join(PATCH_PATH, "deforested")
    
    # Load forest patches
    forest_files = [f for f in os.listdir(forest_dir) if f.endswith('.npy')][:num_samples]
    for file in forest_files:
        patch = np.load(os.path.join(forest_dir, file))
        forest_patches.append((patch, file))
    
    # Load deforested patches
    deforest_files = [f for f in os.listdir(deforest_dir) if f.endswith('.npy')][:num_samples]
    for file in deforest_files:
        patch = np.load(os.path.join(deforest_dir, file))
        deforest_patches.append((patch, file))
    
    return forest_patches, deforest_patches

def create_rgb(data, indices=[2,1,0]):
    rgb = np.zeros((data.shape[0], data.shape[1], 3), dtype=np.float32)
    for i in range(3):
        if indices[i] < data.shape[2]:
            rgb[:,:,i] = data[:,:,indices[i]]
    return enhance_image(rgb)

def calculate_ndvi(data, red_idx=2, nir_idx=3):
    red, nir = data[:,:,red_idx], data[:,:,nir_idx]
    ndvi = np.zeros_like(red)
    valid = (nir + red) > 0
    ndvi[valid] = (nir[valid] - red[valid]) / (nir[valid] + red[valid])
    return ndvi

def get_prediction(model, patch):
    prediction = model.predict(patch[np.newaxis, ...], verbose=0)
    pred_class = int(np.argmax(prediction[0]))
    confidence = float(prediction[0][pred_class])
    return pred_class, confidence, prediction[0]

def generate_feature_importance(model, patch):
    importances = []
    baseline_pred = model.predict(patch[np.newaxis, ...], verbose=0)
    baseline_class = np.argmax(baseline_pred[0])
    baseline_conf = baseline_pred[0][baseline_class]
    
    for i in range(patch.shape[2]):
        modified = patch.copy()
        modified[:,:,i] = 0
        mod_pred = model.predict(modified[np.newaxis, ...], verbose=0)
        mod_class = np.argmax(mod_pred[0])
        mod_conf = mod_pred[0][mod_class]
        
        if mod_class != baseline_class:
            importance = 1.0
        else:
            importance = abs(baseline_conf - mod_conf) / baseline_conf
        importances.append(importance)
    return importances

def plot_spectral_signatures(forest_patch, deforest_patch, current_patch):
    forest_sig = np.mean(forest_patch, axis=(0, 1))
    deforest_sig = np.mean(deforest_patch, axis=(0, 1))
    current_sig = np.mean(current_patch, axis=(0, 1))
    
    wavelengths = [460, 550, 640, 850, 1650, 2200]  # nm
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(wavelengths, forest_sig, 'g-', linewidth=2, label='Typical Forest')
    ax.plot(wavelengths, deforest_sig, 'r-', linewidth=2, label='Typical Deforested')
    ax.plot(wavelengths, current_sig, 'b--o', linewidth=3, label='Current Patch')
    
    ax.set_xlabel('Wavelength (nm)')
    ax.set_ylabel('Reflectance')
    ax.set_title('Spectral Signature Comparison')
    ax.grid(True)
    ax.legend()
    
    return fig

def process_uploaded_patch(uploaded_file):
    """Process an uploaded numpy file as a patch"""
    if uploaded_file is None:
        return None
    
    # Create a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix='.npy') as tmp_file:
        # Write the uploaded file data to the temporary file
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name
    
    try:
        # Load the numpy array from the temporary file
        patch = np.load(tmp_path)
        
        # Check if the patch has the expected dimensions
        if len(patch.shape) != 3 or patch.shape[2] < 4:
            st.error(f"Invalid patch format. Expected shape (height, width, channels) with at least 4 channels. Got {patch.shape}")
            return None
        
        return patch, uploaded_file.name
    except Exception as e:
        st.error(f"Error loading patch: {e}")
        return None
    finally:
        # Remove the temporary file
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

# === Main Dashboard ===
def decision_dashboard():
    st.title("Deforestation Detection Decision Explanation")
    
    # Load model and patches
    model = load_deforestation_model()
    forest_patches, deforest_patches = load_patches()
    
    # Sidebar
    st.sidebar.title("Analysis Options")
    
    # Add file upload option in sidebar
    st.sidebar.subheader("Upload Custom Patch")
    uploaded_file = st.sidebar.file_uploader("Upload a .npy patch file", type=["npy"])
    
    use_uploaded = False
    if uploaded_file is not None:
        uploaded_result = process_uploaded_patch(uploaded_file)
        if uploaded_result is not None:
            use_uploaded = st.sidebar.checkbox("Use uploaded patch", value=True)
    
    if not use_uploaded:
        patch_type = st.sidebar.radio("Select patch type", ["Forest", "Deforested"])
        
        # Main content
        if patch_type == "Forest":
            if not forest_patches:
                st.error("No forest patches available.")
                return
                
            selected_idx = st.selectbox("Select forest patch", 
                                      range(len(forest_patches)),
                                      format_func=lambda i: forest_patches[i][1])
            patch, filename = forest_patches[selected_idx]
            true_label = "Forest"
        else:
            if not deforest_patches:
                st.error("No deforested patches available.")
                return
                
            selected_idx = st.selectbox("Select deforested patch", 
                                      range(len(deforest_patches)),
                                      format_func=lambda i: deforest_patches[i][1])
            patch, filename = deforest_patches[selected_idx]
            true_label = "Deforested"
    else:
        # Use the uploaded patch
        patch, filename = uploaded_result
        # For uploaded patches, we don't know the true label
        true_label = "Unknown"
    
    # Get prediction
    pred_class, confidence, probabilities = get_prediction(model, patch)
    pred_label = "Deforested" if pred_class == 1 else "Forest"
    
    # Create layout
    col1, col2 = st.columns([3, 2])
    
    with col1:
        # Visualizations
        st.subheader("Visual Analysis")
        
        tab1, tab2, tab3 = st.tabs(["RGB & NDVI", "Spectral Signature", "Feature Importance"])
        
        with tab1:
            # Create RGB and NDVI visualizations
            rgb = create_rgb(patch)
            ndvi = calculate_ndvi(patch)
            
            fig, ax = plt.subplots(1, 2, figsize=(10, 5))
            ax[0].imshow(rgb)
            ax[0].set_title("RGB")
            ax[0].axis('off')
            
            im = ax[1].imshow(ndvi, cmap='RdYlGn', vmin=-1, vmax=1)
            ax[1].set_title("NDVI")
            ax[1].axis('off')
            plt.colorbar(im, ax=ax[1])
            
            plt.tight_layout()
            st.pyplot(fig)
        
        with tab2:
            # Get reference patches for comparison
            forest_ref = forest_patches[0][0] if forest_patches else patch
            deforest_ref = deforest_patches[0][0] if deforest_patches else patch
            
            # Plot spectral signatures
            fig = plot_spectral_signatures(forest_ref, deforest_ref, patch)
            st.pyplot(fig)
            
            st.write("""
            **Key Spectral Regions:**
            - **Visible (400-700nm):** Vegetation absorbs red/blue light
            - **NIR (700-1300nm):** Vegetation reflects strongly
            - **SWIR (1300-2500nm):** Sensitive to moisture content
            """)
        
        with tab3:
            # Generate feature importance
            importances = generate_feature_importance(model, patch)
            
            # Visualize band importance
            band_names = ["Blue", "Green", "Red", "NIR", "SWIR1", "SWIR2"]
            
            fig, ax = plt.subplots(figsize=(10, 6))
            bars = ax.bar(band_names, importances, color=['navy', 'green', 'red', 'purple', 'brown', 'gray'])
            
            # Add value labels on top of bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{height:.2f}', ha='center', va='bottom')
            
            ax.set_xlabel('Spectral Band')
            ax.set_ylabel('Importance Score')
            ax.set_title('Band Importance for Classification')
            ax.grid(axis='y', linestyle='--', alpha=0.7)
            
            st.pyplot(fig)
    
    with col2:
        # Prediction results
        st.subheader("Model Decision")
        
        # Show prediction
        if true_label != "Unknown":
            correct_pred = pred_label == true_label
            if correct_pred:
                st.success(f"? Predicted: {pred_label}")
            else:
                st.error(f"? Predicted: {pred_label}")
        else:
            st.info(f"Predicted: {pred_label}")
        
        st.write(f"**True Label:** {true_label}")
        st.write(f"**Confidence:** {confidence:.4f}")
        
        # Probabilities visualization
        fig, ax = plt.subplots(figsize=(8, 2))
        bar_colors = ['green', 'red']
        ax.barh(['Forest', 'Deforested'], probabilities, color=bar_colors)
        ax.set_xlim(0, 1)
        ax.set_title('Class Probabilities')
        st.pyplot(fig)
        
        # Statistics
        st.subheader("Vegetation Metrics")
        
        # Calculate metrics
        ndvi = calculate_ndvi(patch)
        mean_ndvi = np.mean(ndvi)
        low_ndvi_pct = np.mean(ndvi < 0.2) * 100
        
        # Show metrics
        st.metric("Mean NDVI", f"{mean_ndvi:.3f}")
        st.metric("Low NDVI %", f"{low_ndvi_pct:.1f}%")
        
        # Decision explanation
        st.subheader("Decision Explanation")
        
        # Simple decision factors
        factors = []
        
        if mean_ndvi < 0.3:
            factors.append(f"Low average NDVI ({mean_ndvi:.2f})")
        else:
            factors.append(f"High average NDVI ({mean_ndvi:.2f})")
            
        if low_ndvi_pct > 40:
            factors.append(f"Large portion ({low_ndvi_pct:.1f}%) of area has low vegetation")
        
        # NIR/Red ratio
        nir_red_ratio = np.mean(patch[:,:,3]) / np.mean(patch[:,:,2])
        if nir_red_ratio > 1.5:
            factors.append(f"High NIR/Red ratio ({nir_red_ratio:.2f}) suggests healthy vegetation")
        else:
            factors.append(f"Low NIR/Red ratio ({nir_red_ratio:.2f}) suggests vegetation stress")
        
        # List factors
        for i, factor in enumerate(factors):
            st.write(f"{i+1}. {factor}")

# === Dashboard Selection ===
def main():
    st.sidebar.title("Deforestation Dashboard")
    dashboard_type = st.sidebar.radio("Select Dashboard", ["Decision Explainer"])
    
    if dashboard_type == "Decision Explainer":
        decision_dashboard()

if __name__ == "__main__":
    main()