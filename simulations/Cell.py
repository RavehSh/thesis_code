class Cell:
    growth_rate = 1
    noise_std = 1
    single_lineage=True

    @classmethod
    def set_growth_rate(cls, growth_rate):
        cls.growth_rate = growth_rate

    @classmethod
    def set_noise_std(cls, noise_std):
        cls.noise_std = noise_std

    def __init__(self, birth_volume: float, n_origins: float):
        self.birth_volume = birth_volume
        self.n_origins = n_origins

    def initiate_replication(self):
        self.n_origins *= 2

    def divide(self):
        if self.single_lineage:
            pass
        pass

