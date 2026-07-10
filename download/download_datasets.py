from galaxy_datasets import gz_decals_5

catalog, label_cols = gz_decals_5(
    root='/home/flynn/work/datasets/astro/gzd-5', train=True, download=True
)
