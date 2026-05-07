def split_data(df, split_ratio=0.85):

    split_date = df['Date'].quantile(split_ratio)

    train = df[df['Date'] <= split_date]
    val = df[df['Date'] > split_date]

    return train, val