"""Bounded explanation request validation; offsets always address the original title."""


def explanation_options(value, title):
    enabled = value.get("explain", False)
    if type(enabled) is not bool:
        raise ValueError("explain phải là true hoặc false")
    language = value.get("language", "und")
    if not isinstance(language, str) or language not in {"en", "vi", "und"}:
        raise ValueError("Ngôn ngữ không được hỗ trợ")

    def spans(key, limit):
        items = value.get(key, [])
        if not isinstance(items, list) or len(items) > limit:
            raise ValueError(f"{key}: tối đa {limit} cụm chữ")
        result = []
        for item in items:
            if (
                not isinstance(item, (list, tuple))
                or len(item) != 2
                or any(type(offset) is not int for offset in item)
                or not 0 <= item[0] < item[1] <= len(title)
                or not title[item[0] : item[1]].strip()
            ):
                raise ValueError(f"{key}: vị trí cụm chữ không hợp lệ")
            result.append(list(item))
        result.sort()
        if any(a[1] > b[0] for a, b in zip(result, result[1:], strict=False)):
            raise ValueError(f"{key}: các cụm chữ không được chồng nhau")
        return result

    reviewed, protected = spans("spans", 8), spans("protected_spans", 16)
    if any(a < y and b > x for a, b in reviewed for x, y in protected):
        raise ValueError("Cụm cần đo trùng với cụm được bảo vệ")
    grid = value.get("occlusion_grid", 6)
    group_size = value.get("text_group_size", 1)
    if type(grid) is not int or grid not in (4, 6, 8):
        raise ValueError("Lưới ảnh phải là 4, 6 hoặc 8")
    if type(group_size) is not int or group_size not in (1, 2):
        raise ValueError("Cụm chữ phải gồm 1 hoặc 2 từ")
    return dict(explain=enabled, language=language, spans=reviewed, protected_spans=protected,
                occlusion_grid=grid, text_group_size=group_size)
