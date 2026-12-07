#!/bin/sh
# Restart the arm server (robot-arm-server service) and wait until it is
# listening on port 5000 again. Use it when the Mac can't connect.
#
#   ~/Freenove_Robot_Arm_Kit_for_Raspberry_Pi/Server/restart-server.sh

set -u
echo "Restarting robot arm server..."
sudo systemctl restart robot-arm-server || exit 1

i=0
while [ "$i" -lt 30 ]; do
    line=$(ss -tln | grep ':5000 ')
    if [ -n "$line" ]; then
        addr=$(echo "$line" | awk '{print $4}')
        echo "OK: server is listening on $addr - connect the Mac to ${addr%:5000}"
        exit 0
    fi
    i=$((i + 1))
    sleep 1
done

echo "Server did not come back on port 5000 within 30 s. Recent log:"
journalctl -u robot-arm-server -n 15 --no-pager
exit 1
