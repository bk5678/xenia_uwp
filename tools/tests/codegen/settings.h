// Released under the BSD license in LICENSE.
#include "xenia/base/cvar.h"
#undef DEFINE_bool
#define DEFINE_bool(name, value, ...) namespace cvars { bool name = value; }
