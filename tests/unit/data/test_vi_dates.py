from data.vi_dates import say_dates


def test_spoken_date():
    assert say_dates("Tôi gửi thư vào ngày 5 tháng 4 năm 2025.") == (
        "Tôi gửi thư vào ngày mùng năm tháng tư năm hai ngàn hai mươi lăm.")


def test_slash_dates():
    assert say_dates("Sinh ngày 20/11/1990.") == "Sinh ngày hai mươi tháng mười một năm một ngàn chín trăm chín mươi."
    assert say_dates("Hẹn 1/1/2027 nhé") == "Hẹn ngày mùng một tháng một năm hai ngàn hai mươi bảy nhé"
    assert say_dates("Lễ vào ngày 2/9.") == "Lễ vào ngày mùng hai tháng chín."


def test_existing_mung_is_not_repeated():
    assert say_dates("mùng 3 tháng 4") == "mùng ba tháng tư"
    assert say_dates("ngày mồng 10 tháng 12") == "ngày mồng mười tháng mười hai"


def test_years_before_2000():
    assert say_dates("năm 1900") == "năm một ngàn chín trăm"
    assert say_dates("năm 1905") == "năm một ngàn chín trăm lẻ năm"
    assert say_dates("năm 1975") == "năm một ngàn chín trăm bảy mươi lăm"
    assert say_dates("năm 1789") == "năm 1789"


def test_years_after_2000():
    assert say_dates("năm 2000") == "năm hai ngàn"
    assert say_dates("năm 2005") == "năm hai ngàn lẻ năm"
    assert say_dates("năm 2014") == "năm hai ngàn mười bốn"


def test_non_dates_are_unchanged():
    for text in ("Tỷ số là 2/3.", "Chuyến xe số 12 dừng gần nhà ga.", "Còn 5 ngày nữa.",
                 "Lãi 4,5 phần trăm mỗi tháng 1.5 lần", "ngày 40/13/2025", "Có 2025 người."):
        assert say_dates(text) == text
