import wandb
import pandas as pd

if __name__ == '__main__':
    api = wandb.Api(api_key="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")
    run = api.run("uniqravi23/uw_madison_gi_tract/runs/alpodcvu")

    rows = list(run.scan_history())  # full history (paginated)
    df = pd.DataFrame(rows)

    df.to_csv("uw_madison_gi_tract_se_with_res_unet_uw_madison_gi_tract_first_run.csv", index=False)
    print(df.shape, df.columns[:20])