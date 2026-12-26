import type { JsonSchema, SplitSpec, Task } from '@contracts/src'
import { NODE_TYPE_BY_ID, pipelineType } from '@contracts/src'

/** Formulaire de split du type de tâche : ses stratégies seulement, et les colonnes sans lesquelles E1 refuse le découpage. */
export function splitFormSchema(task: Task, strategy: SplitSpec['strategy']): JsonSchema {
  const schema = NODE_TYPE_BY_ID['data.split'].params_schema, pt = pipelineType(task)
  const required = [
    ...(schema.required ?? []),
    ...pt.roles.filter((r) => r.required).map((r) => r.role),
    ...(strategy === 'group' ? ['group_column'] : strategy === 'time' ? ['time_column'] : strategy === 'stratified' ? ['target'] : []),
  ]
  return { ...schema, required: [...new Set(required)], properties: { ...schema.properties, strategy: { ...schema.properties!.strategy, enum: pt.split_strategies } } }
}
