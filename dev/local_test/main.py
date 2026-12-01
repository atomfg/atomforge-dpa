def main():
    print("Hello from local-test!")

def _build_atype_map() -> dict[int, int]:
        """

        Build a mapping from atomic numbers to the model's expected atype indices.
        """
        from ase.data import chemical_symbols
        from deepmd.infer import DeepPot
        model = DeepPot("DPA-3.2-5M")

        type_map: list[str] = model.get_type_map()
        atype_map: dict[int, int] = {}
        for atomic_number, symbol in enumerate(chemical_symbols):
            if symbol in type_map:
                atype_map[atomic_number] = type_map.index(symbol)
        return atype_map

if __name__ == "__main__":
    type_map = _build_atype_map()
    print(type_map)
