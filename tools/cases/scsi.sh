# virtio-scsi with four request queues (one per CPU), a 1 MiB scsi-hd at
# target 0, LUN 0, and at LUN 1 a 1 MiB null-co disk whose requests take
# 4 s (latency-ns), longer than the driver's 2 s command timeout: the
# command error handling path (QUERY TASK, ABORT TASK) runs against it.
requires_tests=(test_scsi_block test_scsi_raw_commands test_scsi_tmf test_scsi_mq
  test_scsi_sense test_scsi_sense_device test_scsi_eh test_scsi_event_reset test_cmd_scsi)
qemu_args() {
  truncate -s 1M "$W/scsi.img"
  disk_drive "$W/scsi.img" sd0
  printf '%s\n' -device virtio-scsi-pci,id=scsi0,num_queues=4 \
    -device scsi-hd,drive=sd0,scsi-id=0,lun=0 \
    -drive "driver=null-co,size=1M,latency-ns=4000000000,read-zeroes=on,if=none,id=sd1" \
    -device scsi-hd,drive=sd1,scsi-id=0,lun=1
}
# Every TMF response (ABORT TASK .. QUERY TASK SET on LUN 0, ABORT TASK on
# absent LUN 5, AN query/subscribe) and the timed-out read recovered by
# ABORT TASK.
check() {
  grep -aq '^vscsi mq: queues 4 ' "$LOG" &&
    grep -aq '^vscsi tmf: 0 0 11 0 0 0 0 0 12 0 [0-9]* 0 [0-9]*' "$LOG" &&
    grep -aq '^vscsi eh: read 110' "$LOG" &&
    grep -aq '^scsi: command [0-9]* timed out, recovered by ABORT TASK' "$LOG"
}
