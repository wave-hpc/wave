from __future__ import annotations

import os
import urllib.request
from datetime import timedelta
from pathlib import Path
from typing import Optional
from zipfile import ZipFile

import pandas as pd

VESSIM_DATASETS: dict[str, dict[str, str]] = {
    "solcast2022_germany": {
        "actual": "solcast2022_germany_actual.csv",
        "forecast": "solcast2022_germany_forecast.csv",
        "fill_method": "bfill",
        "url": "",
    },
    "solcast2022_global": {
        "actual": "solcast2022_global_actual.csv",
        "forecast": "solcast2022_global_forecast.csv",
        "fill_method": "bfill",
        "url": "",
    },
    "watttime2023_caiso-north": {
        "actual": "watttime2023_caiso-north_actual.csv",
        "forecast": "watttime2023_caiso-north_forecast.csv",
        "fill_method": "ffill",
        "url": "",
    },
}


def load_dataset(dataset: str, dir_path: Path, params: Optional[dict] = None) -> dict:
    """Loads a packaged dataset, downloading it only when a source URL is configured."""
    if dataset not in VESSIM_DATASETS:
        raise ValueError(f"Dataset '{dataset}' not found. Available datasets are: "
                         f"{', '.join(list(VESSIM_DATASETS.keys()))}")

    if params is not None:
        allowed_parameters = ["scale", "start_time", "use_forecast"]
        for key in params.keys():
            if key not in allowed_parameters:
                raise ValueError(f"Parameter '{key}' not allowed. "
                                 f"Allowed parameters are: {allowed_parameters}.")

    scale = _get_parameter(params, "scale", default=1.0)
    start_time = _get_parameter(params, "start_time", default=None)
    use_forecast = _get_parameter(params, "use_forecast", default=True)

    dataset_config = VESSIM_DATASETS[dataset]
    required_files = [dataset_config["actual"]]
    if use_forecast:
        required_files.append(dataset_config["forecast"])

    if not _check_files(required_files, dir_path):
        if not dataset_config["url"]:
            raise RuntimeError(
                "Required dataset files are not present locally and remote sample "
                "dataset URLs are omitted in this anonymous artifact."
            )
        print("Required data files not present locally. Try downloading...")
        os.makedirs(dir_path, exist_ok=True)
        zip_path = dir_path / "dataset.zip"
        try:
            urllib.request.urlretrieve(dataset_config["url"], zip_path)
        except Exception:
            raise RuntimeError(f"Dataset could not be retrieved from url: "
                               f"{dataset_config['url']}")

        with ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(path=dir_path)
        os.remove(zip_path)
        print("Successfully downloaded and unpacked data files.")

    actual = _read_data_from_csv(
        dir_path / dataset_config["actual"], index_cols=[0], scale=scale
    )

    forecast: Optional[pd.Series | pd.DataFrame] = None
    if use_forecast:
        forecast = _read_data_from_csv(
            dir_path / dataset_config["forecast"], index_cols=[0, 1], scale=scale
        )

    if start_time is not None:
        shift = pd.to_datetime(start_time) - actual.index[0]
        print(f"Data is being shifted by {shift}")
        actual.index += shift
        if use_forecast:
            forecast = _shift(forecast, shift)  # type: ignore

    return dict(
        actual=actual,
        forecast=None if not use_forecast else forecast,
        fill_method=dataset_config.get("fill_method", "ffill"),
    )

def load_dataset_csv(dataset: str, dir_path: Path, params: Optional[dict] = None) -> dict:
    """Loads a dataset in CSV format.
        No forecast supported in this version of the function."""
    
    if params is not None:
        allowed_parameters = ["scale", "scale_columns", "start_time", "use_forecast"]
        for key in params.keys():
            if key not in allowed_parameters:
                raise ValueError(f"Parameter '{key}' not allowed. "
                                 f"Allowed parameters are: {allowed_parameters}.")

    scale = _get_parameter(params, "scale", default=1.0)
    scale_columns = _get_parameter(params, "scale_columns", default=None)
    start_time = _get_parameter(params, "start_time", default=None)

    actual = _read_data_from_csv(
        dir_path / dataset, index_cols=[0], scale=scale,
        scale_columns=scale_columns,
    )

    if start_time is not None:
        shift = pd.to_datetime(start_time) - actual.index[0]
        print(f"Data is being shifted by {shift}")
        actual.index += shift


    return dict(
        actual=actual,
        forecast=None,
        fill_method="ffill",    # nao entendo o proposito disto. Alternativa é "bfill"
    )


def _get_parameter(params: Optional[dict], key: str, default):
    if params is None:
        return default
    return params.get(key, default)


def _check_files(files: list[str], base_dir: Path) -> bool:
    """Check whether files are present in specified base directory."""
    for file in files:
        path = os.path.join(base_dir, file)
        if not os.path.isfile(path):
            return False
    return True


def _read_data_from_csv(
    path: Path, index_cols: list[int], scale: float = 1.0,
    scale_columns: list[str] | None = None,
) -> pd.Series | pd.DataFrame:
    """Retrieves a dataframe from a csv file and transforms it.
    
    Args:
        scale_columns: If provided, only these columns are multiplied by `scale`.
            All other columns are left unchanged. If None, all columns are scaled.
    """
    df = pd.read_csv(path, index_col=index_cols)
    
    if isinstance(df.index, pd.MultiIndex):
        index: pd.MultiIndex = df.index
        for i, level in enumerate(index.levels):
            index = index.set_levels(pd.to_datetime(level), level=i)
        df.index = index
    else:
        df.index = pd.to_datetime(df.index)

    df.sort_index(inplace=True)

    if scale_columns is not None:
        for col in scale_columns:
            if col in df.columns:
                df[col] = df[col] * scale
    else:
        df = df * scale

    return df.astype(float)


def _shift(df: pd.Series | pd.DataFrame, shift: timedelta) -> pd.Series | pd.DataFrame:
    """Shifts indices of the given DataFrame by a timedelta."""
    if isinstance(df.index, pd.MultiIndex):
        index: pd.MultiIndex = df.index
        for i, level in enumerate(index.levels):
            index = index.set_levels(level + shift, level=i)
        df.index = index
    else:
        df.index += shift
    return df
