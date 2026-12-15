import ex1
import ex2
import ex3
import common as kg


def main():
    option = kg.mode()
    ex1.main(option)
    ex2.main(option)
    ex3.main(option)
    kg.table(
        "_b1",
        [
            ["computation", "rtol", "atol", "max_step"],
            ["fixed reference", *ex1.REFERENCE],
            ["fixed check", *ex1.CHECK],
            ["rough reference", *kg.REFERENCE[:2], f"{kg.REFERENCE[2]}/omega_N"],
            ["rough check", *kg.CHECK[:2], f"{kg.CHECK[2]}/omega_N"],
        ],
    )

    print("All reference gates passed.")


if __name__ == "__main__":
    main()
