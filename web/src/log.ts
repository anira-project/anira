// The web layer's own logging: the console sink every scope's registry writes its records to by
// default (Registry.logSink), and which Anira.setLogSink() puts on the main thread when called
// without a sink.
import { anira_log_level } from './abi/enums'
import type { LogRecord } from './registry'

/** The console sink: one line per record, at the console level of its anira level. */
export const consoleLogSink = (record: LogRecord): void => {
  const line = `[${record.group}] ${record.message}`
  switch (record.level) {
    case anira_log_level.ANIRA_LOG_ERROR:
      console.error(line)
      break
    case anira_log_level.ANIRA_LOG_WARNING:
      console.warn(line)
      break
    case anira_log_level.ANIRA_LOG_INFO:
      console.info(line)
      break
    default:
      console.debug(line)
  }
}
