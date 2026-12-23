from collections import Counter

from gesture_template_store import load_template_records


def main():
    totals = Counter()
    for template in load_template_records():
        totals[template["name"]] += len(template["points"])

    for name, count in sorted(totals.items()):
        print(f"{name}: {count}")


if __name__ == "__main__":
    main()
