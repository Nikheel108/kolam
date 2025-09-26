# streamlit_app.py
import streamlit as st
from kolam_toolkit import process_image
import tempfile, os
from PIL import Image

st.title("Kolam Analyzer & Recreator")
st.write("Upload a photo of a Kolam (pulli/pulli kolam preferred). The app will warp, detect dots, infer grid, and attempt a single-stroke recreation.")

uploaded = st.file_uploader("Upload image", type=["jpg","jpeg","png"])
if uploaded:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    tmp.write(uploaded.getvalue())
    tmp.close()
    st.image(Image.open(tmp.name), caption="Input image", use_column_width=True)
    if st.button("Process image"):
        with st.spinner("Processing..."):
            outdir = os.path.join("streamlit_out")
            os.makedirs(outdir, exist_ok=True)
            results = process_image(tmp.name, out_dir=outdir, debug=False)
        st.success("Done — see outputs below")
        st.image(Image.open(results['warped']), caption="Warped")
        st.image(Image.open(results['dots_overlay']), caption="Detected dots")
        st.image(Image.open(results['traced_overlay']), caption="Traced overlay")
        st.image(Image.open(results['recreated']), caption="Clean recreation")
        st.markdown(f"Download outputs from `./{outdir}` on the server.")
