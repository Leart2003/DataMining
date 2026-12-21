import matplotlib.pyplot as plt


class DataExplorer:
    """Helps us understand the data before we change it."""

    def __init__(self, df):
        self.df = df

    def show_basic_info(self):
        print("\n--- BASIC INFO ---")
        print("Rows and columns:", self.df.shape)
        print(self.df.head())
        print(self.df.dtypes)

    def show_data_quality(self):
        print("\n--- DATA QUALITY ---")
        print("Missing values:", self.df.isnull().sum().sum())
        print("Duplicate rows:", self.df.duplicated().sum())

    def show_statistics(self):
        print("\n--- STATISTICS ---")
        print(self.df.describe().T)

    def show_class_distribution(self):
        print("\n--- NORMAL (0) vs ATTACK (1) ---")
        print(self.df["label"].value_counts())
        print("\n--- ATTACK CATEGORIES ---")
        print(self.df["attack_cat"].value_counts())

    def plot_attack_categories(self):
        self.df["attack_cat"].value_counts().plot(kind="bar")
        plt.title("Attack categories")
        plt.tight_layout()
        plt.savefig("attack_categories.png")
        plt.close()

    def run(self):
        self.show_basic_info()
        self.show_data_quality()
        self.show_statistics()
        self.show_class_distribution()
        self.plot_attack_categories()
