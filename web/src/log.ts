// The web layer's own logging: the records it writes through anira's log (logWarning, in the web
// group), and the console sink every scope's registry writes its records to by default
// (Registry.logSink), which Anira.setLogSink() puts on the main thread when called without a sink.
import type { AniraBindings } from './abi/bindings'
import { anira_log_level } from './abi/enums'
import type { LogRecord } from './registry'

/** The log group of the web layer's own records, the twin of `k_web` in src/utils/Logger.h. */
const WEB_LOG_GROUP = 'anira.web'

/**
 * A function that writes one Warning record in the web group through anira's log (`anira_log`),
 * so it reaches the sinks every record of anira's reaches on the thread that writes it.
 */
export const logWarning =
  (abi: Pick<AniraBindings, 'anira_log'>) =>
  (message: string): void =>
    abi.anira_log(anira_log_level.ANIRA_LOG_WARNING, WEB_LOG_GROUP, message)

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
