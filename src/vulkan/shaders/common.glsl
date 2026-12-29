// SPDX-License-Identifier: MIT
// Shared declarations for Gail compute shaders.
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require

// Code-block table entry (4 words): band, absolute x, absolute y, w | h << 8 | orient << 16 | comp << 20
#define CB_W(p) int((p) & 0xFFu)
#define CB_H(p) int(((p) >> 8) & 0xFFu)
#define CB_ORIENT(p) int(((p) >> 16) & 0xFu)
#define CB_COMP(p) uint(((p) >> 20) & 0xFu)

#define MAX_PASSES 64
#define MAX_PLANES 24
