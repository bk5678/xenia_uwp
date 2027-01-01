// Released under the BSD license in LICENSE.
#include "settings.h"
#undef DEFINE_uint32
#define DEFINE_uint32(name, value, ...) namespace cvars { uint32_t name = value; }
