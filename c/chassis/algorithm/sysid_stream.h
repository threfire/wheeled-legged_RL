#ifndef SYSID_STREAM_H
#define SYSID_STREAM_H

#include <stdint.h>

/* 单生产者，SWD 只读。AXI SRAM 已由 main.c 配成不可缓存。
 * 一轮内序号不回绕，只有槽号回绕。开写前先公布 reserved，防止
 * 主机把正在覆盖的旧槽误当成完整帧。两个代号包围整份头。 */
#define SYSID_SLOTS 256U
#define SYSID_SLOT(n) ((n) % SYSID_SLOTS)
#define SYSID_MAGIC 0x31474F4CU  /* LOG1 */

typedef struct {
    uint32_t generation, magic, stride, capacity;
    uint32_t run_id, expected, status, published, reserved, generation_end;
} SysidStream;
_Static_assert(sizeof(SysidStream) == 40, "LOG1 header");
extern volatile SysidStream sysid_stream;

static inline void stream_begin(uint32_t run_id, uint32_t expected)
{
    uint32_t next = sysid_stream.generation + 2U;
    if (!next) next = 2U;
    sysid_stream.generation_end = next - 1U;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    sysid_stream.generation = next;
    sysid_stream.run_id = run_id ? run_id : next / 2U;
    sysid_stream.expected = expected;
    sysid_stream.status = 1U;
    sysid_stream.published = sysid_stream.reserved = 0U;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    sysid_stream.generation_end = next;
}

static inline void stream_reserve(uint32_t index)
{
    sysid_stream.reserved = index + 1U;
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

static inline void stream_publish(uint32_t index)
{
    __atomic_thread_fence(__ATOMIC_RELEASE);
    sysid_stream.published = index + 1U;
}

static inline void stream_finish(uint32_t status)
{
    __atomic_thread_fence(__ATOMIC_RELEASE);
    sysid_stream.status = status;
}
#endif
