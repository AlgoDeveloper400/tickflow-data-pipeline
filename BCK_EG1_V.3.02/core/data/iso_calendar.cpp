#include "core/data/iso_calendar.h"

namespace core::data {

IsoWeek iso_week_of(std::chrono::year_month_day ymd) {
    using namespace std::chrono;

    const sys_days sd{ymd};
    const weekday wd{sd};
    const int iso_dow = static_cast<int>(wd.iso_encoding());  // Mon=1 ... Sun=7
    const sys_days thursday = sd + days{4 - iso_dow};
    const year_month_day thu_ymd{thursday};

    const int iso_year = static_cast<int>(thu_ymd.year());
    const sys_days jan1{year{iso_year} / January / 1};
    const int day_of_year = static_cast<int>((thursday - jan1).count()) + 1;
    const unsigned iso_week = static_cast<unsigned>((day_of_year - 1) / 7 + 1);

    return {iso_year, iso_week};
}

}  // namespace core::data
