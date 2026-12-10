/** WebGL counters and CPU duration from the most recently completed render call. */
export interface RenderPerformanceSnapshot {
  renderSubmitCpuMs: number
  drawCalls: number
  triangles: number
  points: number
  lines: number
}

/** Exact durations and WebGL counters from the most recently completed calls. */
export interface RuntimePerformanceSnapshot extends RenderPerformanceSnapshot {
  pipelineCpuMs: number
  visualSimulationCpuMs: number
}

export function createRuntimePerformanceSnapshot(): RuntimePerformanceSnapshot {
  return {
    pipelineCpuMs: 0,
    visualSimulationCpuMs: 0,
    renderSubmitCpuMs: 0,
    drawCalls: 0,
    triangles: 0,
    points: 0,
    lines: 0,
  }
}
