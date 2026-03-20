# coding=utf-8


def parse_bool(value):

    if value in ["True", "true", "1"]:
        return True

    if value in ["False", "false", "0"]:
        return False

    if value in ["None", "none", "null"]:
        return None

    raise ValueError("Invalid boolean value: {}".format(value))


def parse_int_list(value):

    if value is None:
        return None

    if value == "|" or value == "":
        return []

    return [int(x) for x in value.split(",")]


def parse_str_list(value):

    if value is None:
        return None

    if value == "|" or value == "":
        return []

    return value.split(",")