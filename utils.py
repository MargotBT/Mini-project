import pandas as pd
import xarray as xr
import os

DATA_PATH = "data"


def load_coffee_data(file_name: str) -> pd.DataFrame:
    """
    Load coffee production data from the data folder.
    """
    path = os.path.join(DATA_PATH, file_name)
    return pd.read_csv(path)


def load_temperature_data(file_name: str) -> xr.Dataset:
    """
    Load temperature dataset stored in NetCDF format.
    """
    path = os.path.join(DATA_PATH, file_name)
    return xr.open_dataset(path)

def load_precip_data(file_name: str) -> xr.Dataset:
    """
    Load temperature dataset stored in NetCDF format.
    """
    path = os.path.join(DATA_PATH, file_name)
    return xr.open_dataset(path)

def process_country_data(fp_country):
    # fp_country est déjà un DataFrame (car load_coffee_data retourne un pd.read_csv)
    df_country = fp_country.copy()

    # Set 'Year' as the index
    df_country.set_index('Year', inplace=True)

    elements_counts = df_country['Element'].value_counts()
    elements_to_combine = elements_counts[elements_counts > 1].index

    combined_data = pd.DataFrame()

    # Process data for each element
    for element in elements_to_combine:
        if element in df_country['Element'].values:
            values = df_country[df_country['Element'] == element]['Value']
            unit = df_country[df_country['Element'] == element]['Unit'].iloc[0]
            combined_data[f"{element} ({unit})"] = values

    # Repeat each year three times
    combined_data = combined_data.reindex(combined_data.index.repeat(3))

    # Drop duplicates and NaNs
    combined_data = combined_data.loc[~combined_data.index.duplicated(keep='first')]
    combined_data.dropna(axis=1, how='all', inplace=True)
    combined_data.dropna(axis=0, how='all', inplace=True)

    combined_data.sort_index(inplace=True)

    return combined_data