import pandas as pd
import holidays

# US holidays
us_holidays = holidays.US()


def create_features(group):

    group = group.copy()

    # Lag features
    group['lag_1'] = group['Total'].shift(1)
    group['lag_7'] = group['Total'].shift(7)
    group['lag_30'] = group['Total'].shift(30)

    # Rolling features
    group['rolling_mean_7'] = (
        group['Total']
        .rolling(window=7)
        .mean()
    )

    group['rolling_std_7'] = (
        group['Total']
        .rolling(window=7)
        .std()
    )

    # Date features
    group['month'] = group['Date'].dt.month

    group['weekofyear'] = (
        group['Date']
        .dt.isocalendar()
        .week
        .astype(int)
    )

    group['quarter'] = (
        group['Date']
        .dt.quarter
    )

    # Holiday flag
    holiday_dates = pd.to_datetime(
        list(us_holidays.keys())
    )

    group['is_holiday'] = (
        group['Date']
        .isin(holiday_dates)
        .astype(int)
    )

    return group


def apply_feature_engineering(df):

    processed_groups = []

    for state in df['State'].unique():

        state_df = df[
            df['State'] == state
        ].copy()

        state_df = create_features(state_df)

        processed_groups.append(state_df)

    final_df = pd.concat(
        processed_groups,
        ignore_index=True
    )

    # Drop NA created from lagging
    final_df = final_df.dropna()

    return final_df