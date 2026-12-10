#!/bin/sh
# The study, call by call: the runs, then the tables and figures drawn from them. A --name is a
# run; a run made by several calls holds the cases of each. Run from the repo root, .venv active.
# A run simulates only the cases its name does not hold yet, so with results/ as stored the runs
# do nothing, and with results/ empty this is the whole study. RUN=echo FIG=echo lists the calls.
set -e
RUN=${RUN:-python -m scripts.run}
FIG=${FIG:-python -m scripts.figures}
WILDER=config/wilder.yaml
WHITE=config/white_river.yaml   # the same station and pond on the unregulated White River
# Pond sizes, days of mean inflow. The plant's own pond, 0.54, is the call without --storage-days.
PONDS="0 0.01 0.02 0.05 0.1 0.25 0.5 1 1.5 2 3 3.5 4 5 6 7 8 10 12 15 20 30 50 100"
FEWER_PONDS="0 0.1 0.25 1 2 3 5 10 20 50 100"
ALL_FORECASTS="perfect persistence nwm nwm-shifted"
SHOWN="perfect persistence nwm-shifted"   # the forecasts a figure shows: NWM is the one corrected to the gauge
EVERY_DAY=monday+tuesday+wednesday+thursday+friday+saturday+sunday

# ---- runs ----------------------------------------------------------------------------------

# base case, and the forecasts beside it
$RUN $WILDER --name base
$RUN $WILDER --name nwm --forecast $ALL_FORECASTS

# the same cases with every hour kept, and with storms scaled
$RUN $WILDER --name weeks --hourly --storm-scale 1 1.4 2
$RUN $WILDER --name weeks --hourly --forecast nwm nwm-shifted

# storms scaled at the plant's own pond: June to February, then spring as well
$RUN $WILDER --name storms --storm-scale 1 1.1 1.2 1.4 2
$RUN $WILDER --name storms --storm-scale 1.4 --spring-storm-scale 1.4

# pond size: each forecast, storms scaled, dam releases known a day, the schedule fixed at midnight
$RUN $WILDER --name storage --window-days 30 --forecast $ALL_FORECASTS
$RUN $WILDER --name storage --window-days 30 --forecast $ALL_FORECASTS --storage-days $PONDS
$RUN $WILDER --name storage --window-days 30 --storm-scale 1.4 2
$RUN $WILDER --name storage --window-days 30 --storm-scale 1.4 2 --storage-days $PONDS
$RUN $WILDER --name storage --window-days 30 --known-days 1 --storage-days 0.1 0.5 1 2 5 10 20 50
$RUN $WILDER --name storage --window-days 30 --lead-h 0 --storage-days 0.02 0.05 0.1 0.5 1 2 5 10 20 50

# forecast error scaled, against pond size
$RUN $WILDER --name error --window-days 30 --error-scale 0.25 0.5 0.75 1 \
    --storage-days 0.01 0.02 0.05 0.1 0.25 0.5 0.75 1 1.5 2 3 5 10 20

# sensitivity: one setting changed at a time, at the plant's own pond and at a 5-day pond
for POND in "--name sensitivity" "--name sensitivity_5d --storage-days 5"; do
    $RUN $WILDER $POND --window-days 30 --price-days 30
    $RUN $WILDER $POND --window-days 30 --price-days 30 --forecast-components natural regulated+passumpsic+natural
    $RUN $WILDER $POND --window-days 30 --price-days 30 --known-days 1 14
    $RUN $WILDER $POND --window-days 30 --price-days 30 --forecast-days 3 10
    $RUN $WILDER $POND --window-days 30 --price-days 30 --lead-h 0
    $RUN $WILDER $POND --window-days 30 --price-days 30 --settlement day-ahead
    $RUN $WILDER $POND --window-days 30 --price-days 30 --mu-scale 0.5 1.5
    $RUN $WILDER $POND --window-days 30 --price-days 7
    $RUN $WILDER $POND --window-days 7 14 --price-days 30
done
$RUN $WILDER --name sensitivity --window-days 3 --price-days 30

# planning window and water value against pond size, beside one LP over the whole period
$RUN $WILDER --name whole_period --window-days 7 30 --mu-scale 0.5 1 1.5
$RUN $WILDER --name whole_period --window-days 7 30 --mu-scale 0.5 1 1.5 --storage-days $FEWER_PONDS
$RUN $WILDER --name whole_period --window-days 60 --storage-days 5 10 20 50 100
$RUN $WILDER --name whole_period --forecast whole-period --window-days 7 30
$RUN $WILDER --name whole_period --forecast whole-period --window-days 7 30 --storage-days $FEWER_PONDS

# recreational releases: calendars, the terms of a release, days chosen by the week and over the season
$RUN $WILDER --name releases --release-on none saturday --forecast $ALL_FORECASTS
$RUN $WILDER --name releases --release-on saturday+sunday --forecast $SHOWN
$RUN $WILDER --name releases --release-on sunday friday
$RUN $WILDER --name releases --release-on saturday --release-cfs 2500 8000
$RUN $WILDER --name releases --release-on saturday --release-length-h 6 8
$RUN $WILDER --name releases --release-on saturday --release-start-h 8 12 14 16
$RUN $WILDER --name releases --release-on saturday+sunday --release-start-h 14
$RUN $WILDER --name releases --release-on saturday+sunday --release-pick 1 --release-notice-days 1 3 5 6 --release-psi ratio mean
$RUN $WILDER --name releases --release-on saturday+sunday --release-pick 1 --release-psi ratio mean --forecast nwm-shifted
$RUN $WILDER --name releases --release-on saturday+sunday --release-pick 1 --forecast nwm
$RUN $WILDER --name releases --release-on friday+saturday+sunday --release-pick 1 --release-psi ratio mean
$RUN $WILDER --name releases --release-on saturday+sunday --release-pick 2 --release-period-weeks 2
$RUN $WILDER --name releases --release-on saturday+sunday --release-pick 4 --release-period-weeks 4
$RUN $WILDER --name releases --release-on saturday+sunday --release-pick 5 10 15 20 25 30 35 --release-period-weeks 0 \
    --release-psi ratio mean --forecast $SHOWN
$RUN $WILDER --name releases --release-on saturday+sunday --release-pick 20 --release-period-weeks 0 --forecast nwm
$RUN $WILDER --name releases --release-on saturday+sunday --release-start-h 14 --release-pick 10 20 30 --release-period-weeks 0 \
    --release-psi ratio mean
$RUN $WILDER --name releases --release-on $EVERY_DAY --release-pick 20 --release-period-weeks 0 --release-psi ratio mean

# releases against pond size
$RUN $WILDER --name releases_storage --window-days 30 --release-on none saturday
$RUN $WILDER --name releases_storage --window-days 30 --release-on none saturday --storage-days $PONDS
$RUN $WILDER --name releases_storage --window-days 30 --release-on saturday+sunday --release-pick 20 --release-period-weeks 0 \
    --release-psi ratio mean
$RUN $WILDER --name releases_storage --window-days 30 --release-on saturday+sunday --release-pick 20 --release-period-weeks 0 \
    --release-psi ratio mean --storage-days $PONDS
$RUN $WILDER --name releases_storage --window-days 30 --release-on saturday+sunday --release-pick 1
$RUN $WILDER --name releases_storage --window-days 30 --release-on saturday+sunday --release-pick 1 --storage-days 0.1 0.25 2

# the plant on the White River
$RUN $WHITE --name white --lead-h 14 0
$RUN $WHITE --name white_storage --window-days 30
$RUN $WHITE --name white_storage --window-days 30 --storage-days $PONDS

# ---- tables --------------------------------------------------------------------------------

$FIG $WILDER years --name base
$FIG $WILDER years --name nwm
for NAME in base nwm storage; do $FIG $WILDER storms --name $NAME; done
for NAME in nwm storage storms error sensitivity sensitivity_5d; do $FIG $WILDER segments --name $NAME; done
for NAME in white white_storage; do $FIG $WHITE segments --name $NAME; done
$FIG $WHITE storms --name white
$FIG $WILDER around --name storage
$FIG $WILDER rules --name weeks --forecast $SHOWN
$FIG $WILDER runs --name nwm base weeks storms storage error sensitivity sensitivity_5d whole_period releases releases_storage \
    white white_storage

# ---- figures -------------------------------------------------------------------------------

$FIG $WILDER hourly --name weeks --days 2020-10-15 2020-10-22 --forecast $SHOWN   # a storm below turbine capacity
$FIG $WILDER hourly --name weeks --days 2022-03-05 2022-03-12 --forecast $SHOWN   # and one above it
$FIG $WILDER pond --name storage --forecast persistence nwm-shifted               # loss against pond size
$FIG $WILDER sweep --name storage --by storm_scale --panels "storms Jun-Feb" --usd   # with storms scaled
$FIG $WILDER cost --name releases --forecast $SHOWN                               # what releases cost
$FIG $WILDER tornado --name sensitivity sensitivity_5d storage                    # sensitivity, at two ponds
$FIG $WILDER window --name whole_period                                           # planning window and water value
$FIG $WILDER psi --name releases                                                  # the two rules for the value of a release made now
$FIG $WILDER terms --name releases                                                # the terms of a release
$FIG $WILDER bias --name nwm                                                      # NWM against the gauge
$FIG $WILDER sweep --name error --split storm --by error_scale --panels "other days" "storm windows"   # forecast error scaled
$FIG $WILDER peaks --name storage error white_storage --forecast persistence nwm-shifted   # the pond where the loss peaks, against forecast error
