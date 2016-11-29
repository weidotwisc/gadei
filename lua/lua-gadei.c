/*
 * lua-gadei.c: lua binding for Gadei
 *
 * Primary contact:
 *     yren@us.ibm.com
 */

#if defined (__cplusplus)
extern "C" {
#endif

#include <string.h>
#include <lua.h>
#include <lauxlib.h>
#include <lualib.h>
/* torch/install/include/TH/generic */
#include <TH/TH.h>
/* torch/install/include */
#include <luaT.h>
/* #include <TH/generic/THStorage.h> */

#if defined (__cplusplus)
}
#endif

#include "GadeiC.h"
#include "commons.h"
typedef struct {
	void  *data;
	long   size;
	int    refcount;
	char   flag;
} lgadei_THStorage;

static int lgadei_init(lua_State *L)
{
	const char *conf;
	int         lid;

	/* Check the arguments are valid. */
	conf = luaL_checkstring(L, 1);
	lid =  luaL_checkint(L, 2);
	if (conf == NULL)
		luaL_error(L, "Please specify your configuration file.");

	initGadei(conf);
	registerAsALearner(lid);

	return 0;
}

static int lgadei_set_ci(lua_State *L)
{

	int         ci;

	/* Check the arguments are valid. */

	ci =  luaL_checkint(L, 1);

	setCI(ci);


	return 0;
}

static int lgadei_set_minibatchsize(lua_State *L)
{

	int         mu;

	/* Check the arguments are valid. */

	mu =  luaL_checkint(L, 1);

	setMiniBatchSize(mu);


	return 0;
}

static int lgadei_copy_in(lua_State *L)
{
	/* THStorage: torch/pkg/torch/lib/TH/generic/THStorage.h */
	lgadei_THStorage  *t;
	const char *type;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);

	copyInParams((float *) t->data);
	
	return 0;
}

static int lgadei_copy_out(lua_State *L)
{
	lgadei_THStorage  *t;
	const char *type;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);

	copyOutParams((float *) t->data);
	
	return 0;
}

static int lgadei_barrier(lua_State *L)
{
	psWorkerBarrier();

	return 0;
}

static int lgadei_push(lua_State *L)
{
	/* THStorage: torch/pkg/torch/lib/TH/generic/THStorage.h */
	lgadei_THStorage  *t;
	const char *type;
	int         rc;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);

	push((float *) t->data);
	
	return 0;
}

static int lgadei_pull(lua_State *L)
{
	/* THStorage: torch/pkg/torch/lib/TH/generic/THStorage.h */
	lgadei_THStorage  *t;
	const char *type;
	int         rc;

	type = luaT_typename(L, 1);
	t = luaT_toudata(L, 1, type);

	int res = pull((float *) t->data);
	//printf("[DEBUG] res from lgadei_pull %d \n", res);
	if(res == 0 ){
	  lua_pushinteger(L, 0);
	}else{
	  lua_pushinteger(L, 1);
	}
	
	return 1;
}

static int lgadei_get_which_epoch(lua_State *L){
	int res = getWhichEpoch();
	lua_pushinteger(L, res); // push integer on the stack
	return 1; // 1 means the number of returns is 1
}

static int lgadei_reclaim(lua_State *L){
  reclaimGadei();
  return 0;
}

static const struct luaL_Reg lgadei_functions[] = {
	{ "init",          lgadei_init   },
	{ "set_ci",		   lgadei_set_ci},
	{ "set_minibatchsize,", lgadei_set_minibatchsize},
	{ "push",          lgadei_push   },
	{ "pull",          lgadei_pull   },
	{ "copy_in",       lgadei_copy_in   },
	{ "copy_out",      lgadei_copy_out  },
	{ "barrier",       lgadei_barrier   },
	{"get_which_epoch", lgadei_get_which_epoch },
	{"reclaim",        lgadei_reclaim},
	/* { "__gc",          lgadei_close         },
	   { "__tostring",  lgadei_tostring  }, */
	{ NULL,            NULL                 },
};
 
int luaopen_liblgadei(lua_State *L)
{
	/* Create the metatable and put it on the stack. */
	luaL_newmetatable(L, "LGadei");
	/* Duplicate the metatable on the stack (We know have 2). */
        lua_pushvalue(L, -1);

	/* Pop the first metatable off the stack and assign it to __index
	 * of the second one. We set the metatable for the table to itself.
	 * This is equivalent to the following in lua:
	 * metatable = {}
	 * metatable.__index = metatable
	lua_setfield(L, -2, "__index");
	 */
 
#if LUA_VERSION_NUM == 501
	/* LUA 5.1, LUAJIT 2.0, LUAJIT 2.1 */
	/* setup obejct methods */
	luaL_register(L, NULL, lgadei_functions);
#else
	/* Set the methods to the metatable that should be accessed via
	 * object:func
	 */
	luaL_setfuncs(L, lgadei_functions, 0);
 
	/* for compile warning luaL_typerror */
	if (false)
		luaL_typerror(L, 0, "holding");
#endif

	return 1;
}

