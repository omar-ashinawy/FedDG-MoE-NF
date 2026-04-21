import os
import shutil
import timm

# --- Choose your desired cache directory ---
# IMPORTANT:  Make sure this directory is WRITABLE!
# desired_cache_dir = "/scratch/st-msheha02-1/Omar/cache"  # Replace with your actual path

# --- Set the TORCH_HOME environment variable ---
# os.environ['TORCH_HOME'] = desired_cache_dir

# --- NOW you can import timm and other PyTorch libraries ---
# The environment variable is already set, so timm will use the custom directory.


model_name = 'vit_base_patch16_clip_224.laion2b'
model = timm.create_model(model_name, pretrained=True)  # This will download to the new location

# # --- Verify the cache directory ---
# actual_cache_dir = timm.models.hub.get_cache_dir()
# print(f"Desired cache directory: {desired_cache_dir}")
# print(f"Actual cache directory (from timm): {actual_cache_dir}")

# # Double-check that the directories are the same (or that the actual one is under the desired)
# if not actual_cache_dir.startswith(desired_cache_dir):
#     print("WARNING: The actual cache directory is not under the desired directory.  Check your setup.")

# # --- Create a tarball of the cache (for transfer to the cluster) ---
# output_filename = 'timm_cache'
# shutil.make_archive(output_filename, 'gztar', actual_cache_dir)
# print(f"Created tarball: {output_filename}.tar.gz")

# # --- Optional:  Show the downloaded files ---
# print("\nDownloaded files in cache:")
# for filename in os.listdir(actual_cache_dir):
#     print(f"  - {filename}")
