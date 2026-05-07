import pandas as pd


def load_data(filepath):
    df = pd.read_excel(filepath)

    # Convert date
    df['Date'] = pd.to_datetime(df['Date'])

    # Sort values
    df = df.sort_values(['State', 'Date'])

    return df


def filter_category(df, category='Beverages'):
    return df[df['Category'] == category]


def fill_missing_dates(group):

    # Get identifiers safely
    state_name = group.iloc[0]['State']
    category_name = group.iloc[0]['Category']

    # Set Date as index
    group = group.set_index('Date')

    # Full weekly date range
    full_range = pd.date_range(
        start=group.index.min(),
        end=group.index.max(),
        freq='W'
    )

    # Reindex
    group = group.reindex(full_range)

    # Restore columns
    group['State'] = state_name
    group['Category'] = category_name

    # Restore Date column
    group.index.name = 'Date'

    # Fill missing Total values
    group['Total'] = group['Total'].interpolate()

    # Reset index
    group = group.reset_index()

    return group


def preprocess_data(df):

    processed_groups = []

    for state in df['State'].unique():

        state_df = df[df['State'] == state].copy()

        processed_state = fill_missing_dates(state_df)

        processed_groups.append(processed_state)

    final_df = pd.concat(processed_groups, ignore_index=True)

    # Final forward fill
    final_df['Total'] = final_df['Total'].ffill()

    return final_df